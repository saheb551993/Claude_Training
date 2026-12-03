"""Shared singletons: embedder and the loaded index (vectors, BM25, graph)."""
import json
import re
from functools import lru_cache

import networkx as nx
import numpy as np

from app.config import get_settings


@lru_cache
def get_embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(get_settings().embedding_model, device="cpu")
    m.max_seq_length = 1024
    return m


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self):
        from rank_bm25 import BM25Okapi
        d = get_settings().index_dir
        self.vectors = np.load(d / "vectors.npy")
        self.chunks = json.loads((d / "chunks.json").read_text())
        self.by_id = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.graph = nx.node_link_graph(json.loads((d / "graph.json").read_text()), edges="links")
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def allowed(self, area: str | None) -> np.ndarray:
        if not area:
            return np.ones(len(self.chunks), bool)
        return np.array([c["meta"]["practice_area"] == area for c in self.chunks])

    def vector_search(self, qvec, k: int, area: str | None = None) -> list[tuple[int, float]]:
        scores = self.vectors @ qvec
        scores = np.where(self.allowed(area), scores, -1)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > -1]

    def bm25_search(self, query: str, k: int, area: str | None = None) -> list[tuple[int, float]]:
        scores = np.where(self.allowed(area), self.bm25.get_scores(tokenize(query)), -1)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


@lru_cache
def get_index() -> Index:
    return Index()


def rrf(rank_lists: list[list[int]], k: int) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion; rank_lists are ordered lists of chunk indices."""
    scores: dict[int, float] = {}
    for lst in rank_lists:
        for r, idx in enumerate(lst):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
