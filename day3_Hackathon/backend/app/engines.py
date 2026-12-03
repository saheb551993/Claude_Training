"""The three RAG engines. Graph RAG is a LangGraph StateGraph with a bounded sufficiency loop."""
import re
import threading
import time
from typing import TypedDict

import networkx as nx
import numpy as np
from langgraph.graph import END, StateGraph

from app.runtime import get_runtime
from app.engines_common import get_embedder, get_index, rrf
from app.indexer import _ALIAS_LOOKUP, normalise_entity
from app.llm import ask, ensure_footer, parse_json, system_prompt

_GENERIC_ALIASES = {"the re", "target", "buyer", "the buyer", "the target", "regulator", "the regulator", "the department", "re", "mac"}

WORKFLOW = {
    "nodes": [
        {"id": "expand", "label": "Query Expansion", "kind": "prep", "desc": "Embed question, link known entities"},
        {"id": "vector", "label": "Vector Search", "kind": "retrieval", "desc": "bge-m3 similarity, top 12"},
        {"id": "bm25", "label": "BM25 Search", "kind": "retrieval", "desc": "Keyword match, top 12"},
        {"id": "graph", "label": "Graph Traversal", "kind": "graph", "desc": "k-hop walk from seed entities"},
        {"id": "fuse", "label": "RRF Fusion", "kind": "fusion", "desc": "Reciprocal Rank Fusion, constant 60"},
        {"id": "rerank", "label": "Rerank", "kind": "fusion", "desc": "Re-score fused candidates"},
        {"id": "check", "label": "Sufficiency Check", "kind": "control", "desc": "Enough evidence? else widen hops"},
        {"id": "synthesize", "label": "Synthesis", "kind": "llm", "desc": "Sonnet 5.5 writes the cited answer"},
    ],
    "edges": [
        {"source": "expand", "target": "vector"}, {"source": "expand", "target": "bm25"},
        {"source": "vector", "target": "graph"}, {"source": "bm25", "target": "fuse"},
        {"source": "graph", "target": "fuse"}, {"source": "fuse", "target": "rerank"},
        {"source": "rerank", "target": "check"}, {"source": "check", "target": "synthesize"},
        {"source": "check", "target": "graph", "loop": True, "label": "not enough evidence: widen hops (max 2)"},
    ],
}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def embed_query(text: str) -> np.ndarray:
    return get_embedder().encode([text], normalize_embeddings=True, show_progress_bar=False)[0]


def _sources(idxs, scores=None):
    idx = get_index()
    out = []
    for n, i in enumerate(idxs):
        c = idx.chunks[i]
        out.append({"doc_id": c["meta"]["doc_id"], "source_file": c["meta"]["source_file"], "location": c["location"],
                    "snippet": c["text"][:320], "score": round(float(scores[n]), 4) if scores is not None else None})
    return out


def synthesize(question: str, area: str, idxs: list[int], timings: dict) -> tuple[str, dict]:
    idx = get_index()
    ctx = "\n\n".join(f"[{n + 1}] ({idx.chunks[i]['meta']['doc_id']}, {idx.chunks[i]['meta']['source_file']}, "
                      f"{idx.chunks[i]['location']}; effective {idx.chunks[i]['meta']['effective_date']}; "
                      f"{idx.chunks[i]['meta']['amendment_type']})\n{idx.chunks[i]['text']}" for n, i in enumerate(idxs))
    t0 = time.perf_counter()
    answer, usage = ask(system_prompt(area), f"CONTEXT:\n{ctx}\n\nQUESTION: {question}", max_tokens=4000)
    timings["llm"] = _ms(t0)
    return ensure_footer(answer), usage


def _finish(engine, question, area, idxs, scores, timings, t_start, loops=0):
    answer, usage = synthesize(question, area, idxs, timings)
    timings["total"] = _ms(t_start)
    return {"engine": engine, "answer": answer, "sources": _sources(idxs, scores), "timings_ms": timings,
            "usage": {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")},
            "loops": loops, "retrieved": [get_index().chunks[i]["chunk_id"] for i in idxs]}


def run_standard(question, area, restrict=False, **_):
    t0, timings = time.perf_counter(), {"retrieval": 0.0, "graph": 0.0}
    t = time.perf_counter()
    hits = get_index().vector_search(embed_query(question), get_runtime().top_k_standard, area if restrict else None)
    timings["retrieval"] = _ms(t)
    return _finish("standard", question, area, [i for i, _ in hits], [s for _, s in hits], timings, t0)


HYDE_SYS = ("You write hypothetical reference passages for retrieval (HyDE). Return ONLY a JSON array of {n} strings. Each is a "
            "120-word passage in the style of an official Indian regulatory/legal document that would answer the question, "
            "each from a DISTINCT angle: (1) statutory/regulatory text with section numbers, (2) penalties, interest and compliance "
            "consequences, (3) contractual / commercial / audit-control implications. Use formal domain vocabulary.")


def run_hyde(question, area, restrict=False, **_):
    t0, timings = time.perf_counter(), {"retrieval": 0.0, "graph": 0.0}
    rt = get_runtime()
    n = rt.hyde_passages
    t = time.perf_counter()
    try:
        text, _ = ask(HYDE_SYS.format(n=n), question, max_tokens=900)
        passages = [str(p) for p in parse_json(text)][:n]
    except Exception:
        passages = []
    timings["hyde_generation"] = _ms(t)
    t = time.perf_counter()
    idx, lists = get_index(), []
    for q in passages + [question]:
        lists.append([i for i, _ in idx.vector_search(embed_query(q), max(rt.candidate_pool, rt.top_k_hyde * 2), area if restrict else None)])
    fused = rrf(lists, rt.rrf_k)[:rt.top_k_hyde]
    timings["retrieval"] = _ms(t) + timings["hyde_generation"]
    return _finish("hyde", question, area, [i for i, _ in fused], [s for _, s in fused], timings, t0)


# ---------------------------- Graph RAG (LangGraph) ----------------------------
class GState(TypedDict, total=False):
    question: str
    area: str
    restrict: bool
    disabled: list
    selected: list
    edges_off: list
    loop_off: bool
    qvec: object
    seeds: list
    vec_rank: list
    bm25_rank: list
    graph_rank: list
    fused: list
    top: list
    top_scores: list
    hop: int
    loops: int
    timings: dict


def _find_seeds(question: str) -> list[str]:
    g, q = get_index().graph, question.lower()
    seeds = {normalise_entity(a) for a in _ALIAS_LOOKUP if a not in _GENERIC_ALIASES and len(a) >= 3
             and re.search(rf"\b{re.escape(a)}\b", q)}
    seeds |= {n for n in g.nodes if len(n) >= 4 and n.lower() in q}
    return [s for s in seeds if s in g]


def _active(s: GState, node: str) -> bool:
    return node not in (s.get("disabled") or [])


_LOCK = threading.Lock()


def _timed(s: GState, key: str, t: float):
    with _LOCK:
        s["timings"][key] = round(s["timings"].get(key, 0.0) + _ms(t), 1)


def n_expand(s: GState):
    if not _active(s, "expand"):
        return {"seeds": [], "qvec": embed_query(s["question"])}
    t = time.perf_counter()
    out = {"seeds": _find_seeds(s["question"]), "qvec": embed_query(s["question"])}
    _timed(s, "retrieval", t)
    return out


def n_vector(s: GState):
    if not _active(s, "vector"):
        return {"vec_rank": []}
    t = time.perf_counter()
    r = [i for i, _ in get_index().vector_search(s["qvec"], get_runtime().candidate_pool, s["area"] if s.get("restrict") else None)]
    _timed(s, "retrieval", t)
    return {"vec_rank": r}


def n_bm25(s: GState):
    if not _active(s, "bm25"):
        return {"bm25_rank": []}
    t = time.perf_counter()
    r = [i for i, _ in get_index().bm25_search(s["question"], get_runtime().candidate_pool, s["area"] if s.get("restrict") else None)]
    _timed(s, "retrieval", t)
    return {"bm25_rank": r}


def n_graph(s: GState):
    if not _active(s, "graph"):
        return {"graph_rank": []}
    t = time.perf_counter()
    idx = get_index()
    g: nx.MultiDiGraph = idx.graph
    off = set(s.get("edges_off") or [])
    if off:  # honour edges the user switched off in the graph canvas
        ug = nx.Graph()
        ug.add_nodes_from(g.nodes)
        ug.add_edges_from((u, v) for u, v, d in g.edges(data=True) if f"{u}|{d.get('relation', '')}|{v}" not in off)
    else:
        ug = g.to_undirected(as_view=True)
    selected = set(s.get("selected") or [])
    seeds = set(s.get("seeds") or [])
    top_ids = {idx.chunks[i]["chunk_id"] for i in (s.get("vec_rank") or [])[:3]}
    if top_ids:  # also seed from entities mentioned in the top vector hits
        seeds |= {n for n, d in g.nodes(data=True) if top_ids & set(d.get("chunks", []))}
    if selected:
        seeds &= selected
    allowed = idx.allowed(s["area"] if s.get("restrict") else None)
    scores: dict[int, float] = {}
    for seed in seeds:
        for node, dist in nx.single_source_shortest_path_length(ug, seed, cutoff=s["hop"]).items():
            if selected and node not in selected:
                continue
            w = 1.0 / (1 + dist)
            cids = set(g.nodes[node].get("chunks", []))
            for u, v, ed in g.edges(node, data=True):
                if f"{u}|{ed.get('relation', '')}|{v}" not in off:
                    cids.add(ed.get("chunk_id"))
            for cid in cids:
                j = idx.by_id.get(cid)
                if j is not None and allowed[j]:
                    scores[j] = scores.get(j, 0.0) + w
    rank = [j for j, _ in sorted(scores.items(), key=lambda x: -x[1])][:15]
    _timed(s, "graph", t)
    return {"graph_rank": rank}


def n_fuse(s: GState):
    t = time.perf_counter()
    lists = [l for l in (s.get("vec_rank"), s.get("bm25_rank"), s.get("graph_rank")) if l]
    fused = rrf(lists, get_runtime().rrf_k)[:get_runtime().candidate_pool] if _active(s, "fuse") and lists else \
        [(i, 0.0) for l in lists[:1] for i in l[:12]]
    _timed(s, "retrieval", t)
    return {"fused": fused}


def n_rerank(s: GState):
    t = time.perf_counter()
    fused = s.get("fused") or []
    if not fused:
        return {"top": [], "top_scores": []}
    idx = get_index()
    if _active(s, "rerank"):
        sims = [(i, float(idx.vectors[i] @ s["qvec"])) for i, _ in fused]
        # lightweight rerank: semantic similarity + small bonus for fusion rank
        scored = sorted(((i, sim + 0.05 * (1 - k / len(fused))) for k, (i, sim) in enumerate(sims)), key=lambda x: -x[1])
    else:
        scored = [(i, sc) for i, sc in fused]
    top = scored[:get_runtime().top_k_graph]
    top_ids = [i for i, _ in top]
    # document-adjacency expansion: clauses next to a top hit (e.g. Clause 8 beside Clause 9) are often needed together
    allowed = idx.allowed(s["area"] if s.get("restrict") else None)
    extra = []
    for i in top_ids:
        did, _, n = idx.chunks[i]["chunk_id"].partition("::")
        for nb in (int(n) - 1, int(n) + 1):
            j = idx.by_id.get(f"{did}::{nb}")
            if j is not None and allowed[j] and j not in top_ids and j not in extra:
                extra.append(j)
    top_ids += extra[:5]
    scores = [sc for _, sc in top] + [0.0] * (len(top_ids) - len(top))
    _timed(s, "retrieval", t)
    return {"top": top_ids, "top_scores": scores}


def n_check(s: GState):
    return {}


def route_check(s: GState) -> str:
    sufficient = (not _active(s, "check") or not _active(s, "graph") or s.get("graph_rank")
                  or s.get("loop_off") or s.get("loops", 0) >= get_runtime().max_loops or not s.get("seeds") and s.get("loops", 0) >= 1)
    if sufficient:
        return "synthesize"
    return "loop"


def n_loop(s: GState):
    return {"hop": s["hop"] + 1, "loops": s.get("loops", 0) + 1}


def n_synth(s: GState):
    return {}


def _build_graph():
    g = StateGraph(GState)
    for name, fn in [("expand", n_expand), ("vector", n_vector), ("bm25", n_bm25), ("graph", n_graph), ("fuse", n_fuse),
                     ("rerank", n_rerank), ("check", n_check), ("loop", n_loop), ("synthesize", n_synth)]:
        g.add_node(name, fn)
    g.set_entry_point("expand")
    # vector and BM25 run in parallel; graph traversal is seeded from the vector hits; BM25 results are read at fusion
    for a, b in [("expand", "vector"), ("expand", "bm25"), ("vector", "graph"), ("bm25", END), ("graph", "fuse"),
                 ("fuse", "rerank"), ("rerank", "check"), ("loop", "graph"), ("synthesize", END)]:
        g.add_edge(a, b)
    g.add_conditional_edges("check", route_check, {"synthesize": "synthesize", "loop": "loop"})
    return g.compile()


_GRAPH_APP = None


def _resolve_disabled(disabled, disabled_edges):
    """Edge toggles: an edge into Fusion switches off its source list; the check->graph loop edge only switches the loop
    off; any other disabled edge skips the stage it feeds."""
    nodes = set(disabled or [])
    for e in disabled_edges or []:
        src, _, tgt = e.partition(">")
        if (src, tgt) == ("check", "graph") or not tgt:
            continue
        nodes.add(src if tgt == "fuse" else tgt)
    nodes.discard("synthesize")
    return sorted(nodes), "check>graph" in (disabled_edges or [])


def run_graph(question, area, restrict=False, disabled=None, selected=None, deselected_edges=None, disabled_edges=None, **_):
    global _GRAPH_APP
    _GRAPH_APP = _GRAPH_APP or _build_graph()
    nodes_off, loop_off = _resolve_disabled(disabled, disabled_edges)
    t0 = time.perf_counter()
    timings = {"retrieval": 0.0, "graph": 0.0}
    state = _GRAPH_APP.invoke({"question": question, "area": area, "restrict": restrict, "disabled": nodes_off, "loop_off": loop_off,
                               "selected": selected or [], "edges_off": deselected_edges or [], "hop": get_runtime().hop_radius, "loops": 0,
                               "timings": timings})
    out = _finish("graph", question, area, state.get("top") or [], state.get("top_scores"), state["timings"], t0,
                  loops=state.get("loops", 0))
    out["seeds"] = state.get("seeds", [])
    return out


ENGINES = {"standard": run_standard, "hyde": run_hyde, "graph": run_graph}


def run_engine(engine: str, question: str, area: str = "tax", restrict: bool = False, disabled=None, selected=None,
               deselected_edges=None, disabled_edges=None) -> dict:
    return ENGINES[engine](question, area, restrict=restrict, disabled=disabled, selected=selected,
                           deselected_edges=deselected_edges, disabled_edges=disabled_edges)
