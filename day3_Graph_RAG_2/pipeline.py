"""LangGraph pipeline for Steps 1-6 plus KPI evaluation."""
import json
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from config import EVAL_PATH, GRAPH_PATH, SAMPLE_DIR, UPLOAD_DIR, Hyperparams
from steps import embedder
from steps.chunker import chunk_documents
from steps.graph_index import build_graph, graph_kpis, save_graph
from steps.loader import SUPPORTED, load_document
from steps.tokenizer import tokenize_chunks
from steps.vectordb import rebuild_collection

# (node name, step number, label, optional?)
NODES = [("load_data", 1, "Data format", False), ("chunk", 2, "Chunking", False),
         ("tokenize", 3, "Tokenization", True), ("embed", 4, "Embedding", False),
         ("index", 5, "Indexing (graph)", True), ("vector_store", 6, "Vector DB", False)]


class State(TypedDict, total=False):
    files: list
    hp: dict
    skip: list
    docs: list
    chunks: list
    tok_stats: dict
    embeddings: Any
    graph: Any
    graph_kpis: dict
    error: str
    trace: list


def _log(s, name):
    return (s.get("trace") or []) + [name]


def n_load(s):
    docs = []
    for name, data in s["files"]:
        try:
            docs += load_document(name, data)
        except Exception as e:
            return {"error": f"{name}: {e}", "trace": _log(s, "load_data")}
    return {"docs": docs, "trace": _log(s, "load_data"),
            **({} if docs else {"error": "No readable text found in input."})}


def n_chunk(s):
    hp = s["hp"]
    tok = embedder.get_tokenizer()
    count = lambda t: len(tok.encode(t, add_special_tokens=False))
    try:
        chunks = chunk_documents(s["docs"], hp["chunk_size"], hp["chunk_overlap"], count)
    except ValueError as e:
        return {"error": str(e), "trace": _log(s, "chunk")}
    return {"chunks": chunks, "trace": _log(s, "chunk"), **({} if chunks else {"error": "No chunks produced."})}


def n_tokenize(s):
    if "tokenize" in s.get("skip", []):
        return {"trace": _log(s, "tokenize (skipped)")}
    chunks, stats = tokenize_chunks(s["chunks"], embedder.get_tokenizer())
    return {"chunks": chunks, "tok_stats": stats, "trace": _log(s, "tokenize")}


def n_embed(s):
    return {"embeddings": embedder.embed_texts([c["text"] for c in s["chunks"]]), "trace": _log(s, "embed")}


def n_index(s):
    from networkx import Graph
    if "index" in s.get("skip", []):
        save_graph(Graph(), GRAPH_PATH)
        return {"graph": Graph(), "graph_kpis": graph_kpis(Graph()), "trace": _log(s, "index (skipped)")}
    g = build_graph(s["docs"], s["chunks"], s["embeddings"], s["hp"]["similarity_threshold"])
    save_graph(g, GRAPH_PATH)
    return {"graph": g, "graph_kpis": graph_kpis(g), "trace": _log(s, "index")}


def n_vector(s):
    rebuild_collection(s["chunks"], s["embeddings"])
    return {"trace": _log(s, "vector_store")}


def _route(s):
    return "end" if s.get("error") else "next"


def build_pipeline():
    g = StateGraph(State)
    fns = {"load_data": n_load, "chunk": n_chunk, "tokenize": n_tokenize, "embed": n_embed,
           "index": n_index, "vector_store": n_vector}
    for k, f in fns.items():
        g.add_node(k, f)
    g.add_edge(START, "load_data")
    g.add_conditional_edges("load_data", _route, {"next": "chunk", "end": END})
    g.add_conditional_edges("chunk", _route, {"next": "tokenize", "end": END})
    g.add_edge("tokenize", "embed")
    g.add_edge("embed", "index")
    g.add_edge("index", "vector_store")
    g.add_edge("vector_store", END)
    return g.compile()


def graph_structure():
    """Nodes/edges read from the compiled LangGraph, so the diagram cannot drift from the code."""
    clean = {"__start__": "START", "__end__": "END"}
    seq = ["START"] + [n[0] for n in NODES] + ["END"]
    edges = [(clean.get(e.source, e.source), clean.get(e.target, e.target), bool(e.conditional))
             for e in build_pipeline().get_graph().edges]
    return sorted(edges, key=lambda e: (seq.index(e[0]), seq.index(e[1])))


EDGES_FULL = graph_structure()  # [(src, dst, is_conditional)]
EDGES = [(a, b) for a, b, _ in EDGES_FULL]
COND = {(a, b) for a, b, c in EDGES_FULL if c}


OPTIONAL = {n for n, _, _, opt in NODES if opt}


def edge_locked(edge) -> bool:
    """Edges not touching an optional step (required chain + error exits) cannot be disabled for a run."""
    return not (set(edge) & OPTIONAL)


def compute_skip(node_on: dict, edge_on: dict) -> list:
    """Optional step is skipped if its node is unticked OR any edge touching it is unticked."""
    skip = set()
    for n in OPTIONAL:
        if not node_on.get(n, True):
            skip.add(n)
    for e, on in edge_on.items():
        if not on and not edge_locked(e):
            skip |= set(e) & OPTIONAL
    return sorted(skip)


def sample_files() -> list:
    return [(p.name, p.read_bytes()) for p in sorted(SAMPLE_DIR.iterdir()) if p.suffix in SUPPORTED]


def evaluate_hit_rate(top_k: int) -> float:
    from rag import retrieve
    qa = json.loads(EVAL_PATH.read_text())
    hits = sum(any(h["source"] == q["expected_source"] for h in retrieve(q["q"], top_k, expand=False)) for q in qa)
    return hits / len(qa)


def run_pipeline(files: list, hp: Hyperparams, skip: list | None = None) -> dict:
    t0 = time.perf_counter()
    out = build_pipeline().invoke({"files": files, "hp": hp.dict(), "skip": skip or []})
    latency = time.perf_counter() - t0
    if out.get("error"):
        return {"error": out["error"], "trace": out.get("trace", [])}
    tok = out.get("tok_stats") or {}
    chunks = out["chunks"]
    avg = tok.get("avg_tokens") or (sum(len(c["text"].split()) for c in chunks) / len(chunks))
    kpis = {"chunks": len(chunks), "avg_tokens": round(avg, 1), "latency_s": round(latency, 2),
            "graph_nodes": out["graph_kpis"]["nodes"], "graph_edges": out["graph_kpis"]["edges"],
            "density": round(out["graph_kpis"]["density"], 4), "components": out["graph_kpis"]["components"],
            "hit_rate": round(evaluate_hit_rate(hp.top_k), 3)}
    return {"kpis": kpis, "trace": out["trace"], "hp": hp.dict(), "graph": out["graph"], "chunks": chunks}


if __name__ == "__main__":
    r = run_pipeline(sample_files(), Hyperparams())
    print(r.get("error") or json.dumps({"kpis": r["kpis"], "trace": r["trace"]}, indent=1))
