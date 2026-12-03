"""Steps 2-6: chunking, embeddings, entity-relation graph, dual index persisted to data/index.
Usage (from backend/): python -m app.indexer"""
import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np

from app.config import get_settings
from app.ingest import ingest_corpus
from app.llm import ask, parse_json

warnings.filterwarnings("ignore")

# Step 3: entity normalisation (aliases -> canonical node)
ALIASES = {
    "CBDT": ["cbdt", "central board of direct taxes", "income tax department", "income tax dept", "tax authority",
             "the department", "assessing officer", "income-tax department"],
    "CBIC": ["cbic", "central board of indirect taxes and customs", "indirect tax authority"],
    "RBI": ["rbi", "reserve bank of india", "reserve bank", "the regulator", "regulator"],
    "SEBI": ["sebi", "securities and exchange board of india"],
    "FIU-IND": ["fiu-ind", "financial intelligence unit - india", "financial intelligence unit"],
    "Zenith Components Pvt Ltd": ["zenith components private limited", "zenith components pvt ltd", "zenith components", "zenith", "the target", "target"],
    "Acme Global Holdings Pte Ltd": ["acme global holdings pte ltd", "acme global holdings", "acme", "the buyer", "buyer"],
    "Northbridge Finance Ltd": ["northbridge finance limited", "northbridge finance ltd", "northbridge", "regulated entity", "the re"],
    "Nimbus Cloud Pte Ltd": ["nimbus cloud pte ltd", "nimbus cloud", "nimbus"],
    "Varuna Auto Ltd": ["varuna auto ltd", "varuna auto"],
    "GST Council": ["gst council", "57th gst council"],
    "Material Adverse Change": ["material adverse change", "mac", "mac clause"],
}
_ALIAS_LOOKUP = {a: canon for canon, al in ALIASES.items() for a in al + [canon.lower()]}


def normalise_entity(name: str) -> str:
    n = re.sub(r"\s+", " ", name.strip().strip('"\''))
    key = re.sub(r"^(the|a|an)\s+", "", n.lower())
    return _ALIAS_LOOKUP.get(key) or _ALIAS_LOOKUP.get(n.lower()) or n


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(get_settings().embedding_model)


def chunk_documents(docs, chunk_size: int | None = None, overlap: int | None = None):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from app.runtime import get_runtime
    rt = get_runtime()
    chunk_size, overlap = chunk_size or rt.chunk_size, rt.chunk_overlap if overlap is None else overlap
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(), chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""])
    chunks, counters = [], {}
    for d in docs:
        for piece in splitter.split_text(d.page_content):
            did = d.metadata["doc_id"]
            counters[did] = counters.get(did, 0) + 1
            loc = d.metadata.get("section") or (f"p.{d.metadata['page']}" if "page" in d.metadata else d.metadata.get("record_id", ""))
            chunks.append({"chunk_id": f"{did}::{counters[did]}", "text": piece, "location": str(loc),
                           "meta": {k: v for k, v in d.metadata.items() if k in
                                    ("doc_id", "source_file", "title", "practice_area", "doc_type", "effective_date", "amendment_type")}})
    return chunks


EXTRACT_SYS = ("You extract a compliance knowledge graph. From the passage return ONLY a JSON array of up to 12 triples: "
               '[{"s":"subject entity","st":"type","r":"relation","o":"object entity","ot":"type"}]. '
               "Entity types: Authority, Regulation, Section, Organization, Amount, Obligation, Penalty, Clause, Document, Date, Control. "
               "Use short canonical names (e.g. 'Section 194Z', 'CBDT', 'Zenith Components Pvt Ltd', 'INR 50 lakh'). "
               "Relations are short verb phrases like 'issues', 'amends', 'imposes_penalty', 'threshold', 'triggers', 'indemnifies', 'maps_to'.")


def extract_triples(chunk) -> list[dict]:
    try:
        text, _ = ask(EXTRACT_SYS, chunk["text"][:3500], max_tokens=900)
        triples = parse_json(text)
        return [t for t in triples if isinstance(t, dict) and t.get("s") and t.get("o") and t.get("r")]
    except Exception as e:  # keep indexing robust: a failed chunk contributes no edges
        print("extract failed", chunk["chunk_id"], type(e).__name__)
        return []


def build_graph(chunks, workers: int = 8, progress=None) -> nx.MultiDiGraph:
    from concurrent.futures import as_completed
    results = [None] * len(chunks)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(extract_triples, c): i for i, c in enumerate(chunks)}
        for n, f in enumerate(as_completed(futs), 1):
            results[futs[f]] = f.result()
            if progress:
                progress(n / len(chunks))
    g = nx.MultiDiGraph()
    for ch, triples in zip(chunks, results):
        for t in triples:
            s, o = normalise_entity(str(t["s"])), normalise_entity(str(t["o"]))
            if s == o:
                continue
            for name, typ in ((s, t.get("st", "Entity")), (o, t.get("ot", "Entity"))):
                if name not in g:
                    g.add_node(name, type=str(typ), chunks=[])
                if ch["chunk_id"] not in g.nodes[name]["chunks"]:
                    g.nodes[name]["chunks"].append(ch["chunk_id"])
            g.add_edge(s, o, relation=str(t["r"]), chunk_id=ch["chunk_id"])
    return g


def embed_texts(texts, batch=16):
    from app.engines_common import get_embedder
    return get_embedder().encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


def node2vec_embeddings(g: nx.MultiDiGraph, dim: int = 32, walks: int = 20, length: int = 10, window: int = 3, seed: int = 7):
    """Node2Vec-style structural embeddings (Step 4): biased-free random walks -> windowed co-occurrence ->
    PPMI -> truncated SVD. (The `node2vec` package needs gensim, which has no Python 3.14 build.)"""
    ug = nx.Graph(g)
    nodes = list(ug.nodes)
    if len(nodes) < 3:
        return {}
    ix = {n: i for i, n in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    co = np.zeros((len(nodes), len(nodes)))
    for start in nodes:
        for _ in range(walks):
            walk, cur = [start], start
            for _ in range(length - 1):
                nb = list(ug.neighbors(cur))
                if not nb:
                    break
                cur = nb[rng.integers(len(nb))]
                walk.append(cur)
            for a, u in enumerate(walk):
                for v in walk[a + 1:a + 1 + window]:
                    co[ix[u], ix[v]] += 1
                    co[ix[v], ix[u]] += 1
    total = co.sum() or 1.0
    pr = co.sum(1, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(np.log((co / total) / (pr @ pr.T)), 0)
    ppmi = np.nan_to_num(ppmi, nan=0.0, posinf=0.0, neginf=0.0)
    u, sv, _ = np.linalg.svd(ppmi, full_matrices=False)
    d = min(dim, len(nodes))
    emb = u[:, :d] * np.sqrt(sv[:d])
    return {n: emb[ix[n]].round(4).tolist() for n in nodes}


def build_index(out_dir: Path | None = None, chunk_size: int | None = None, overlap: int | None = None, progress=None):
    """progress(step_name, fraction_0_to_1) is called as the build advances."""
    from datetime import UTC, datetime
    s = get_settings()
    out_dir = Path(out_dir or s.index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    note = progress or (lambda step, frac: None)
    note("Reading documents", 0.0)
    docs = ingest_corpus()
    note("Splitting into chunks", 0.05)
    from app.runtime import get_runtime
    rt = get_runtime()
    chunk_size, overlap = chunk_size or rt.chunk_size, rt.chunk_overlap if overlap is None else overlap
    chunks = chunk_documents(docs, chunk_size, overlap)
    print(f"{len(docs)} units -> {len(chunks)} chunks (size {chunk_size}, overlap {overlap})")
    note("Embedding chunks (bge-m3)", 0.10)
    vecs = embed_texts([c["text"] for c in chunks])
    note("Extracting knowledge graph (LLM)", 0.25)
    g = build_graph(chunks, progress=lambda f: note("Extracting knowledge graph (LLM)", 0.25 + 0.65 * f))
    print(f"graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
    note("Graph embeddings", 0.92)
    n2v = node2vec_embeddings(g)
    np.save(out_dir / "vectors.npy", vecs.astype("float32"))
    (out_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (out_dir / "graph.json").write_text(json.dumps(nx.node_link_data(g, edges="links")), encoding="utf-8")
    (out_dir / "node2vec.json").write_text(json.dumps(n2v), encoding="utf-8")
    (out_dir / "index_meta.json").write_text(json.dumps({"chunk_size": chunk_size, "chunk_overlap": overlap, "n_chunks": len(chunks),
        "n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(), "built_at": datetime.now(UTC).isoformat(timespec="seconds")}))
    note("Done", 1.0)
    return chunks, g


if __name__ == "__main__":
    build_index()
