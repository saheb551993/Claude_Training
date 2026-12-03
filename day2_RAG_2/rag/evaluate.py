"""Offline retrieval sanity check (no LLM, no labels): ablation across retrieval modes.

Queries are synthesised from the corpus itself (one mid-chunk sentence per sampled chunk), so
scores are an OPTIMISTIC proxy (queries share wording with their source). Use them to compare
modes and catch broken indexes - not as a clinical accuracy claim.
"""
from __future__ import annotations

import random
import statistics

from .chunking import split_sentences
from .config import Params
from .index import HybridIndex


def synthetic_queries(index: HybridIndex, n: int, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pool = []
    for c in index.chunks:
        sents = [s for s in split_sentences(c.text) if 8 <= len(s.split()) <= 40]
        if sents:
            pool.append((sents[len(sents) // 2], c.id))
    rng.shuffle(pool)
    return pool[:n]


def run_ablation(index: HybridIndex, p: Params, n: int = 30) -> list[dict]:
    qs = synthetic_queries(index, n)
    if not qs:
        return []
    rows = []
    for mode in HybridIndex.MODES:
        if mode == "hybrid_rerank" and (not p.use_rerank or index.reranker is None):
            continue
        hits_at_k, rr, lat = 0, [], []
        for q, cid in qs:
            res = index.search(q, p, mode)
            lat.append(res.timings_ms["total"])
            ids = [h.chunk.id for h in res.hits]
            if cid in ids:
                hits_at_k += 1
                rr.append(1 / (ids.index(cid) + 1))
            else:
                rr.append(0.0)
        rows.append({
            "mode": mode,
            f"Recall@{p.top_k}": round(hits_at_k / len(qs), 3),
            f"MRR@{p.top_k}": round(statistics.mean(rr), 3),
            "p50 latency (ms)": round(statistics.median(lat), 1),
            "p95 latency (ms)": round(sorted(lat)[max(0, int(0.95 * len(lat)) - 1)], 1),
            "queries": len(qs),
        })
    return rows
