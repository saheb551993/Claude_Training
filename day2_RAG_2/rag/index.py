"""Hybrid retrieval: FAISS HNSW (dense) + BM25 (sparse) -> RRF -> cross-encoder rerank."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, Parent, TokenCounter
from .config import Params

_LEX = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "is", "are", "was", "be", "on",
         "with", "as", "by", "at", "it", "this", "that", "what", "which", "how", "do", "does"}


def lexical_tokens(text: str) -> list[str]:
    """Clinical-aware tokenizer: keeps 'hba1c', '5mg', 'beta-blocker' whole *and* adds the parts."""
    out: list[str] = []
    for tok in _LEX.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        if re.search(r"[-./]", tok):
            out.extend(t for t in re.split(r"[-./]", tok) if t and t not in _STOP)
    return out


def embed_chunks(embedder, chunks: list[Chunk], batch: int) -> np.ndarray:
    vecs = np.array(list(embedder.embed([c.embed_text for c in chunks], batch_size=batch)),
                    dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


@dataclass
class Hit:
    chunk: Chunk
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf: float = 0.0
    rerank: float | None = None


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridIndex:
    MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

    def __init__(self, embedder, reranker, chunks: list[Chunk], parents: dict[str, Parent],
                 vecs: np.ndarray, p: Params):
        self.embedder, self.reranker = embedder, reranker
        self.chunks, self.parents = chunks, parents
        t0 = time.perf_counter()
        d = vecs.shape[1]
        self.faiss = faiss.IndexHNSWFlat(d, p.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.faiss.hnsw.efConstruction = p.hnsw_ef_construction
        self.faiss.add(vecs)
        self.hnsw_build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.bm25 = BM25Okapi([lexical_tokens(c.embed_text) for c in chunks], k1=1.5, b=0.75)
        self.bm25_build_s = time.perf_counter() - t0
        self.dim = d
        self.vec_bytes = int(vecs.nbytes)

    def _dense(self, query: str, p: Params) -> list[tuple[int, float]]:
        q = np.array(list(self.embedder.query_embed(query)), dtype="float32")
        faiss.normalize_L2(q)
        self.faiss.hnsw.efSearch = max(p.hnsw_ef_search, p.k_dense)
        scores, ids = self.faiss.search(q, min(p.k_dense, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def _sparse(self, query: str, p: Params) -> list[tuple[int, float]]:
        toks = lexical_tokens(query)
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        order = np.argsort(-scores)[: p.k_bm25]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def search(self, query: str, p: Params, mode: str = "hybrid_rerank") -> SearchResult:
        t: dict[str, float] = {}
        hits: dict[int, Hit] = {}

        def hit(i: int) -> Hit:
            return hits.setdefault(i, Hit(self.chunks[i]))

        t0 = time.perf_counter()
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            for r, (i, s) in enumerate(self._dense(query, p), 1):
                h = hit(i)
                h.dense_rank, h.dense_score = r, s
        t["dense"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            for r, (i, s) in enumerate(self._sparse(query, p), 1):
                h = hit(i)
                h.bm25_rank, h.bm25_score = r, s
        t["bm25"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        for h in hits.values():  # Reciprocal Rank Fusion
            if h.dense_rank:
                h.rrf += p.w_dense / (p.rrf_k + h.dense_rank)
            if h.bm25_rank:
                h.rrf += p.w_bm25 / (p.rrf_k + h.bm25_rank)
        if mode == "dense":
            ranked = sorted(hits.values(), key=lambda h: h.dense_rank or 1e9)
        elif mode == "bm25":
            ranked = sorted(hits.values(), key=lambda h: h.bm25_rank or 1e9)
        else:
            ranked = sorted(hits.values(), key=lambda h: -h.rrf)
        t["fusion"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if mode == "hybrid_rerank" and p.use_rerank and self.reranker is not None and ranked:
            cand = ranked[: p.rerank_candidates]
            scores = list(self.reranker.rerank(query, [h.chunk.embed_text for h in cand]))
            for h, s in zip(cand, scores):
                h.rerank = float(s)
            ranked = sorted(cand, key=lambda h: -(h.rerank if h.rerank is not None else -1e9))
        t["rerank"] = (time.perf_counter() - t0) * 1000
        t["total"] = sum(t.values())
        return SearchResult(ranked[: p.top_k], t)

    def build_context(self, hits: list[Hit], counter: TokenCounter, max_tokens: int
                      ) -> tuple[str, list[dict], int]:
        """Small-to-big: swap each child hit for its parent section, de-duplicated, within budget."""
        blocks: list[str] = []
        sources: list[dict] = []
        seen: set[str] = set()
        used = 0
        for h in hits:
            par = self.parents[h.chunk.parent_id]
            if par.id in seen:
                continue
            text, toks = par.text, par.tokens
            if used + toks > max_tokens:  # fall back to the precise child chunk
                text, toks = h.chunk.text, h.chunk.tokens
                if used + toks > max_tokens:
                    continue
            seen.add(par.id)
            n = len(sources) + 1
            pages = h.chunk.pages
            label = f"{par.doc} | {par.section}" + (f" | {pages}" if pages else "")
            blocks.append(f'<source id="S{n}" ref="{label}">\n{text}\n</source>')
            sources.append({"id": f"S{n}", "doc": par.doc, "section": par.section, "pages": pages,
                            "text": text, "tokens": toks, "rerank": h.rerank,
                            "dense": h.dense_score, "bm25": h.bm25_score, "rrf": h.rrf})
            used += toks
        return "\n\n".join(blocks), sources, used
