"""LangGraph state machines for Hybrid RAG and Graph RAG. Nodes can be bypassed live (UI tab 3) and each records its latency."""
import operator, time, os
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from .. import config
from ..chunking import extract_entities
from ..costar import build_system_prompt, input_blocked, AREAS
from ..guardrails import is_emergency, is_suicide, scrub, unsafe_output, GUARD_MSG
from ..ingest import redact
from ..retrieval import rrf
from ..tokenization import expand_query
from ..agent import EMERGENCY_MSG, SUICIDE_MSG, ABSTAIN_MSG, LLMUnavailable
from .kg import rule_entities

class State(TypedDict, total=False):
    query: str; area: str; disabled: list; off_nodes: list; off_edges: list; hops: int; generate: bool
    seeds: list; dense: list; sparse: list; scores: dict; cand: list; rerank: dict; hits: list; paths: list
    timings: Annotated[dict, operator.or_]; trace: Annotated[list, operator.add]
    message: str; escalated: bool; abstained: bool; messages: list; answer: str; ttft_ms: float

HYBRID_NODES = ["router", "dense_search", "bm25_search", "rrf_fusion", "reranker", "guardrail_check", "synthesizer"]
HYBRID_EDGES = [("router", "dense_search"), ("router", "bm25_search"), ("dense_search", "rrf_fusion"), ("bm25_search", "rrf_fusion"),
                ("rrf_fusion", "reranker"), ("reranker", "guardrail_check"), ("guardrail_check", "synthesizer")]
GRAPH_NODES = ["router", "entity_extraction", "graph_traversal", "vector_search", "subgraph_fusion", "guardrail_check", "synthesizer"]
GRAPH_EDGES = [("router", "entity_extraction"), ("router", "vector_search"), ("entity_extraction", "graph_traversal"),
               ("graph_traversal", "subgraph_fusion"), ("vector_search", "subgraph_fusion"),
               ("subgraph_fusion", "guardrail_check"), ("guardrail_check", "synthesizer")]
REQUIRED = {"router", "synthesizer"}   # cannot be bypassed

def _off(s, name, edges):
    d = set(s.get("disabled") or [])
    if name in d and name not in REQUIRED: return True
    ins = [e for e in edges if e[1] == name]
    return bool(ins) and all(f"{a}->{b}" in d for a, b in ins)

def _timed(name, edges, fn):
    def node(s):
        t = time.perf_counter()
        if _off(s, name, edges):
            return {"trace": [{"node": name, "status": "bypassed", "ms": 0}], "timings": {name: 0.0}}
        out = fn(s) or {}
        ms = round((time.perf_counter() - t) * 1000, 1)
        out["trace"] = [{"node": name, "status": "ran", "ms": ms}]; out["timings"] = {name: ms}
        return out
    return node

def _synth(agent_r):
    def fn(s):
        if s.get("message") or s.get("escalated"): return {}
        ctx = "\n\n".join(f"[Source: {h['chunk'].source}, {h['chunk'].id}] {h['chunk'].text}" for h in s["hits"])
        msgs = [{"role": "system", "content": build_system_prompt(s.get("area"))},
                {"role": "user", "content": f"<context>\n{ctx}\n</context>\n\nQuestion: {s['query']}"}]
        out = {"messages": msgs}
        if s.get("generate"):
            t = time.perf_counter()
            try:
                from ..agent import SupportAgent
                text, first = [], None
                for tok in SupportAgent(agent_r).stream({"hits": s["hits"], "query": s["query"]}, messages=msgs):
                    first = first or (time.perf_counter() - t) * 1000; text.append(tok)
                ans = "".join(text)
                out["ttft_ms"] = round(first or 0, 1)
            except LLMUnavailable:
                ans = "Retrieved evidence (LLM unavailable):\n" + "\n".join(f"[Source: {h['chunk'].source}, {h['chunk'].id}] {h['chunk'].text}" for h in s["hits"])
            if s.get("area") == "privacy": ans = redact(ans)
            if unsafe_output(ans): ans = GUARD_MSG
            out["answer"] = ans
        return out
    return fn

def _router(s):
    q = scrub(s["query"])
    out = {"query": q}
    if is_emergency(q):
        out.update(escalated=True, message=SUICIDE_MSG if is_suicide(q) else EMERGENCY_MSG, hits=[])
    elif (b := input_blocked(q, s.get("area"))):
        out.update(message=b, hits=[], abstained=False)
    return out

def _skip(s): return bool(s.get("message"))

def _guard(r):
    def fn(s):
        if s.get("message"): return {}
        hits = s.get("hits") or []
        if not hits: return {"abstained": True, "message": ABSTAIN_MSG}
        miss = [h for h in hits if h["rerank"] is None]
        if miss:
            sc = r.score(s["query"], [h["chunk"].id for h in miss])
            for h in miss: h["rerank"] = sc[h["chunk"].id]
        if max(h["rerank"] for h in hits) < config.cfg["rerank"]["min_rerank_score"]:
            return {"abstained": True, "message": ABSTAIN_MSG}
        return {"abstained": False}
    return fn

def _hit(r, cid, scores, dense, sparse, rerank, graph=False):
    return {"chunk": r.index.chunks[cid], "rrf": scores.get(cid, 0), "dense_rank": dense.index(cid) + 1 if cid in dense else None,
            "bm25_rank": sparse.index(cid) + 1 if cid in sparse else None, "graph": graph, "rerank": rerank.get(cid)}

def build_hybrid(r):
    c, rk = config.cfg, config.cfg["rerank"]
    def dense(s):
        if _skip(s): return {}
        return {"dense": r.index.dense(r.emb.embed_query(expand_query(s["query"])), c["retrieval"]["top_k_dense"])}
    def bm25(s):
        if _skip(s): return {}
        return {"sparse": r.index.sparse(expand_query(s["query"]), c["retrieval"]["top_k_bm25"])}
    def fuse(s):
        if _skip(s): return {}
        rc = c["retrieval"]; d, b = s.get("dense") or [], s.get("sparse") or []
        sc = rrf([d, b], rc["rrf_k"], [rc["weight_dense"], rc["weight_bm25"]])
        for cid, hop in r.graph.expand(list(extract_entities(expand_query(s["query"])))).items():
            sc[cid] = sc.get(cid, 0) + rc["graph_boost"] / (hop + 1)
        return {"scores": sc, "cand": sorted(sc, key=lambda x: -sc[x])}
    def rerank(s):
        cand = (s.get("cand") or [])[:max(rk["candidate_pool"], rk["rerank_top_n"])]
        return {"rerank": r._rerank(expand_query(s["query"]), cand) if cand else {}}
    E = HYBRID_EDGES
    def rerank_and_hits(s):
        if _skip(s): return {}
        out = rerank(s) if not _off(s, "reranker", E) else {"rerank": {}}
        sc, d, b = s.get("scores") or {}, s.get("dense") or [], s.get("sparse") or []
        rr = out["rerank"]; cand = s.get("cand") or []
        ranked = sorted(cand[:max(rk["candidate_pool"], rk["rerank_top_n"])], key=lambda x: -rr[x]) if rr else cand
        out["hits"] = [_hit(r, x, sc, d, b, rr) for x in ranked[:rk["rerank_top_n"]]]
        return out
    g = StateGraph(State)
    for n, f in [("router", _router), ("dense_search", dense), ("bm25_search", bm25), ("rrf_fusion", fuse),
                 ("guardrail_check", _guard(r)), ("synthesizer", _synth(r))]:
        g.add_node(n, _timed(n, E, f))
    # reranker node always runs (it picks final hits); bypass only skips the cross-encoder
    def rr_node(s):
        t = time.perf_counter(); bypass = _off(s, "reranker", E)
        out = rerank_and_hits(s); ms = round((time.perf_counter() - t) * 1000, 1)
        out["trace"] = [{"node": "reranker", "status": "bypassed" if bypass else "ran", "ms": ms}]; out["timings"] = {"reranker": ms}
        return out
    g.add_node("reranker", rr_node)
    g.add_edge(START, "router")
    g.add_edge("router", "dense_search"); g.add_edge("router", "bm25_search")
    g.add_edge(["dense_search", "bm25_search"], "rrf_fusion")
    for a, b in [("rrf_fusion", "reranker"), ("reranker", "guardrail_check"), ("guardrail_check", "synthesizer"), ("synthesizer", END)]:
        g.add_edge(a, b)
    return g.compile()

def build_graph_rag(r, kg):
    rc, rk, E = config.cfg["retrieval"], config.cfg["rerank"], GRAPH_EDGES
    def extract(s):
        if _skip(s): return {}
        q = expand_query(s["query"])
        ents = list(dict.fromkeys([*rule_entities(q), *kg.link(q)]))
        return {"seeds": ents}
    def traverse(s):
        if _skip(s): return {}
        seeds = s.get("seeds") or []
        found, paths = kg.traverse(seeds, s.get("hops") or 2, s.get("off_nodes") or [], s.get("off_edges") or [])
        return {"cand": [{"id": c, "hop": h, "n": n} for c, (h, n) in found.items()], "paths": paths}
    def vsearch(s):
        if _skip(s): return {}
        return {"dense": r.index.dense(r.emb.embed_query(expand_query(s["query"])), rc["top_k_dense"])}
    def fuse(s):
        if _skip(s): return {}
        d = s.get("dense") or []; gc = s.get("cand") or []
        sc = rrf([d], rc["rrf_k"], [rc["weight_dense"]])
        for x in gc:   # graph evidence: closer hops and more seed entities score higher
            sc[x["id"]] = sc.get(x["id"], 0) + 5 * rc["graph_boost"] * x["n"] / (x["hop"] + 1)
        gmap = {x["id"]: 5 * rc["graph_boost"] * x["n"] / (x["hop"] + 1) for x in gc}
        pool = sorted(sc, key=lambda x: -sc[x])[:rk["candidate_pool"]]
        pool += [x for x in sorted(gmap, key=lambda x: -gmap[x])[:rk["candidate_pool"] // 2] if x not in pool]
        rr = r._rerank(expand_query(s["query"]), pool) if pool else {}
        final = sorted(rr, key=lambda x: -(rr[x] + gmap.get(x, 0)))[:rk["rerank_top_n"]]   # subgraph evidence boosts linked chunks
        return {"hits": [_hit(r, x, sc, d, [], rr, graph=x in gmap and x not in d) for x in final]}
    g = StateGraph(State)
    for n, f in [("router", _router), ("entity_extraction", extract), ("graph_traversal", traverse), ("vector_search", vsearch),
                 ("subgraph_fusion", fuse), ("guardrail_check", _guard(r)), ("synthesizer", _synth(r))]:
        g.add_node(n, _timed(n, E, f))
    g.add_edge(START, "router"); g.add_edge("router", "entity_extraction"); g.add_edge("router", "vector_search")
    g.add_edge("entity_extraction", "graph_traversal")
    g.add_edge(["graph_traversal", "vector_search"], "subgraph_fusion")
    for a, b in [("subgraph_fusion", "guardrail_check"), ("guardrail_check", "synthesizer"), ("synthesizer", END)]:
        g.add_edge(a, b)
    return g.compile()

class Pipelines:
    """Holds both compiled graphs for one loaded index."""
    def __init__(self, agent, kg):
        self.agent, self.kg, self.r = agent, kg, agent.r
        self.hybrid, self.graph = build_hybrid(self.r), build_graph_rag(self.r, kg)

    def run(self, pipeline, query, area="clinical", disabled=(), off_nodes=(), off_edges=(), hops=None, generate=False):
        t = time.perf_counter()
        s = {"query": query, "area": area, "disabled": list(disabled), "off_nodes": list(off_nodes), "off_edges": list(off_edges),
             "hops": hops or config.cfg.get("graph", {}).get("hops", 2), "generate": generate, "timings": {}, "trace": []}
        out = (self.graph if pipeline == "graph" else self.hybrid).invoke(s)
        out["total_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out.setdefault("hits", []); out.setdefault("abstained", False); out.setdefault("escalated", False)
        return out

def workflow(pipeline):
    nodes, edges = (GRAPH_NODES, GRAPH_EDGES) if pipeline == "graph" else (HYBRID_NODES, HYBRID_EDGES)
    return {"nodes": [{"id": n, "required": n in REQUIRED} for n in nodes],
            "edges": [{"id": f"{a}->{b}", "source": a, "target": b, "conditional": a == "router"} for a, b in edges]}
