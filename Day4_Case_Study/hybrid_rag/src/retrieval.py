"""Step 6: hybrid retrieval - dense + BM25 -> weighted RRF -> graph boost -> cross-encoder rerank."""
import threading, time
import networkx as nx
from . import config
from .chunking import extract_entities
from .tokenization import expand_query

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

class KnowledgeGraph:
    def __init__(self):
        self.g = nx.MultiDiGraph()

    def build(self, chunks, docs):
        for c in chunks:
            self.g.add_node(c.id, kind="chunk")
            for e, t in c.entities.items():
                self.g.add_node(e, kind=t)
                self.g.add_edge(c.id, e, rel="mentions"); self.g.add_edge(e, c.id, rel="mentioned_in")
        for d in docs:
            rel = d.metadata.get("relations")
            if not rel:
                continue
            drug = d.metadata["drug"]
            self.g.add_node(drug, kind="Drug")
            for o in rel["contraindicated_with"]:
                self.g.add_edge(drug, o, rel="contraindicated_with"); self.g.add_edge(o, drug, rel="contraindicated_with")
            for cond in rel["treats"]:
                self.g.add_edge(drug, cond, rel="treats")
        return self

    def expand(self, entities, hops=2):
        """Chunks reachable from query entities via entity-entity relations -> {chunk_id: hop}."""
        found, frontier = {}, {e for e in entities if e in self.g}
        seen = set(frontier)
        for h in range(hops):
            nxt = set()
            for n in frontier:
                for _, m, d in self.g.out_edges(n, data=True):
                    if self.g.nodes[m].get("kind") == "chunk":
                        found.setdefault(m, h)
                    elif d["rel"] != "mentioned_in" and m not in seen:
                        nxt.add(m); seen.add(m)
            frontier = nxt
        return found

def rrf(rank_lists, k=60, weights=None):
    s = {}
    for lst, w in zip(rank_lists, weights or [1.0] * len(rank_lists)):
        for r, cid in enumerate(lst):
            s[cid] = s.get(cid, 0) + w / (k + r + 1)
    return s

class HybridRetriever:
    def __init__(self, index, embedder, graph):
        self.index, self.emb, self.graph = index, embedder, graph
        self._rr = None
        self._lock = threading.Lock()

    def retrieve(self, query, mode="hybrid_rerank", doc_type=None):
        """mode: dense | bm25 | hybrid | hybrid_rerank. Returns (hits, timings_ms)."""
        if mode not in MODES:
            raise ValueError(f"invalid mode {mode!r}; expected one of {MODES}")
        r, rk, T = config.cfg["retrieval"], config.cfg["rerank"], {}
        query = expand_query(query)  # abbreviations/lay terms -> corpus vocabulary
        t = time.perf_counter()
        dense = sparse = []
        if mode != "bm25":
            dense = self.index.dense(self.emb.embed_query(query), r["top_k_dense"], doc_type)
        T["dense"] = time.perf_counter() - t; t = time.perf_counter()
        if mode != "dense":
            sparse = self.index.sparse(query, r["top_k_bm25"], doc_type)
        T["bm25"] = time.perf_counter() - t; t = time.perf_counter()
        scores = rrf([dense, sparse], r["rrf_k"], [r["weight_dense"], r["weight_bm25"]])
        if mode in ("hybrid", "hybrid_rerank"):
            for cid, hop in self.graph.expand(list(extract_entities(query))).items():
                if not doc_type or self.index.chunks[cid].doc_type == doc_type:
                    scores[cid] = scores.get(cid, 0) + r["graph_boost"] / (hop + 1)
        ranked = sorted(scores, key=lambda c: -scores[c])
        T["fusion"] = time.perf_counter() - t; t = time.perf_counter()
        rerank = {}
        if mode == "hybrid_rerank" and rk["enabled"]:
            cand = ranked[:max(rk["candidate_pool"], rk["rerank_top_n"])]
            rerank = self._rerank(query, cand)
            ranked = sorted(cand, key=lambda c: -rerank[c])
        T["rerank"] = time.perf_counter() - t
        n = rk["rerank_top_n"]
        hits = [{"chunk": self.index.chunks[c], "rrf": scores[c],
                 "dense_rank": dense.index(c) + 1 if c in dense else None,
                 "bm25_rank": sparse.index(c) + 1 if c in sparse else None,
                 "graph": c not in dense and c not in sparse,
                 "rerank": rerank.get(c)} for c in ranked[:n]]
        return hits, {k: round(v * 1000, 1) for k, v in T.items()}

    def score(self, query, ids):
        """Relevance probability in [0,1] per chunk id (cross-encoder with explicit sigmoid)."""
        return self._rerank(query, ids)

    def _rerank(self, query, ids):
        with self._lock:
            if self._rr is None:
                import torch
                from sentence_transformers import CrossEncoder
                self._rr = CrossEncoder(config.cfg["rerank"]["reranker_model"], activation_fn=torch.nn.Sigmoid())
        raw = self._rr.predict([(query, self.index.chunks[c].text) for c in ids])
        return {c: float(s) for c, s in zip(ids, raw)}
