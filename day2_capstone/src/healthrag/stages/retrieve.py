"""Stage 5 - Retrieval & rerank.

BM25 + dense (L2-normalized cosine) -> Reciprocal Rank Fusion (stable tie-breaks) -> optional cross-encoder
rerank -> parent expansion -> token-budgeted context.

Deterministic abstention (no LLM call) when:
  * a named identifier / product / lot has no matching document, or
  * the top DENSE cosine similarity over the allowed chunks is below cfg.abstain_threshold (0.40), or
  * no query content term occurs in any allowed chunk AND top cosine < cfg.semantic_floor (calibrated guard), or
  * (BM25-only fallback) the top BM25 score is below the re-based bm25_abstain_score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from healthrag.config import RetrieveConfig
from healthrag.stages.chunk import count_tokens
from healthrag.stages.embed import Embedder, bm25_query_tokens, l2_normalize
from healthrag.stages.index import IndexBundle, allowed_mask
from healthrag.stages.normalize import SynonymMap
from healthrag.triage.models import Domain, Filters

DOMAIN_DOC_TYPES = {Domain.protocol: {"protocol"}, Domain.medical_info: {"med_info"}, Domain.batch_deviation: {"batch_record"},
                    Domain.regulatory: {"regulatory"}, Domain.pharmacovigilance: {"pv_sop"}}


class Reranker(Protocol):
    model_id: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model_id = model_name
        self._m = CrossEncoder(model_name, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._m.predict([(query, t) for t in texts], show_progress_bar=False)]


@dataclass
class Evidence:
    chunk_id: str
    doc_id: str
    doc_key: str
    version: str
    status: str
    doc_type: str
    section: str
    kind: str
    text: str  # expanded (parent table) when applicable, else the chunk text
    chunk_text: str
    parent_id: str
    tokens: int
    dense: float | None = None
    bm25: float | None = None
    rrf: float = 0.0
    rerank: float | None = None


@dataclass
class RetrievalResult:
    evidence: list[Evidence] = field(default_factory=list)
    abstain: bool = False
    abstain_reason: str = ""  # no_documents | below_threshold | bm25_below_threshold | empty
    top_dense: float | None = None
    top_bm25: float | None = None
    mode: str = "hybrid"
    expanded_query: str = ""
    added_terms: list[str] = field(default_factory=list)
    filters_applied: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _filters_to_mask(bundle: IndexBundle, f: Filters, domain: Domain | None, cfg: RetrieveConfig, use_domain: bool):
    exclude = cfg.exclude_superseded and not f.compare_versions and not f.include_superseded and f.version is None
    doc_ids = set(f.doc_ids) or None
    doc_types = DOMAIN_DOC_TYPES.get(domain) if (use_domain and domain and not doc_ids) else None
    mask = allowed_mask(bundle, doc_types=doc_types, doc_ids=doc_ids, product_code=f.product_code, lot=f.batch_lot,
                        version=f.version, exclude_superseded=exclude)
    applied = {"doc_ids": sorted(doc_ids) if doc_ids else None, "doc_types": sorted(doc_types) if doc_types else None,
               "product_code": f.product_code, "batch_lot": f.batch_lot, "version": f.version,
               "exclude_superseded": exclude, "compare_versions": f.compare_versions}
    return mask, applied


def _existence_problem(bundle: IndexBundle, f: Filters) -> str:
    docs = {c.doc_id for c in bundle.chunks}
    if f.doc_ids and not any(d in docs for d in f.doc_ids):
        return f"no document with id {', '.join(f.doc_ids)}"
    if f.product_code and not any(f.product_code in c.product_codes for c in bundle.chunks):
        return f"no document for product {f.product_code}"
    if f.batch_lot and not any(c.lot == f.batch_lot for c in bundle.chunks):
        return f"no batch record for lot {f.batch_lot}"
    return ""


def rrf_fuse(rankings: list[tuple[list[int], float]], k: int, chunk_ids: list[str]) -> list[tuple[int, float]]:
    score: dict[int, float] = {}
    for ranked, weight in rankings:
        for rank, pos in enumerate(ranked, start=1):
            score[pos] = score.get(pos, 0.0) + weight / (k + rank)
    return sorted(score.items(), key=lambda t: (-round(t[1], 12), chunk_ids[t[0]]))


def retrieve(bundle: IndexBundle, query: str, filters: Filters, domain: Domain | None, cfg: RetrieveConfig,
             embedder: Embedder | None, synonyms: SynonymMap | None, reranker: Reranker | None = None) -> RetrievalResult:
    res = RetrievalResult(mode="bm25_only" if (bundle.meta.bm25_only or embedder is None) else "hybrid")
    res.expanded_query, res.added_terms = synonyms.expand_query(query) if synonyms else (query, [])
    problem = _existence_problem(bundle, filters)
    if problem:
        res.abstain, res.abstain_reason = True, "no_documents"
        res.notes.append(problem)
        return res

    qtokens = bm25_query_tokens(res.expanded_query)
    qvec = None
    if res.mode == "hybrid":
        qvec = l2_normalize(embedder.encode_query([res.expanded_query]))[0]

    mask, res.filters_applied = _filters_to_mask(bundle, filters, domain, cfg, use_domain=True)
    dense = bundle.dense_search(qvec, mask, cfg.top_k_dense) if qvec is not None else []
    bm25 = bundle.bm25_search(qtokens, mask, cfg.top_k_bm25)
    weak = (dense[0][1] < cfg.abstain_threshold) if (qvec is not None and dense) else (not bm25 if qvec is None else True)
    if domain and res.filters_applied.get("doc_types") and (weak or not mask.any()):
        mask, res.filters_applied = _filters_to_mask(bundle, filters, domain, cfg, use_domain=False)
        res.notes.append("domain filter relaxed (weak or empty evidence in the inferred document type)")
        dense = bundle.dense_search(qvec, mask, cfg.top_k_dense) if qvec is not None else []
        bm25 = bundle.bm25_search(qtokens, mask, cfg.top_k_bm25)
    if not mask.any():
        res.abstain, res.abstain_reason = True, "no_documents"
        return res

    res.top_dense = dense[0][1] if dense else None
    res.top_bm25 = bm25[0][1] if bm25 else None
    cid = [c.chunk_id for c in bundle.chunks]
    res.candidates = {
        "dense": [{"chunk_id": cid[p], "cosine": round(s, 4)} for p, s in dense[:10]],
        "bm25": [{"chunk_id": cid[p], "score": round(s, 3)} for p, s in bm25[:10]],
    }
    if res.mode == "hybrid":
        if res.top_dense is None or res.top_dense < cfg.abstain_threshold:
            res.abstain, res.abstain_reason = True, "below_threshold"
            return res
        if not bm25 and res.top_dense < cfg.semantic_floor:
            res.abstain, res.abstain_reason = True, "no_lexical_support"
            res.notes.append(f"no query term occurs in the allowed documents and top cosine {res.top_dense:.3f} < {cfg.semantic_floor}")
            return res
    else:
        res.notes.append("BM25-only mode: dense similarity unavailable; re-based BM25 threshold applied")
        if res.top_bm25 is None or res.top_bm25 < cfg.bm25_abstain_score:
            res.abstain, res.abstain_reason = True, "bm25_below_threshold"
            return res

    dscore, bscore = dict(dense), dict(bm25)
    fused = rrf_fuse([([p for p, _ in dense], cfg.dense_weight), ([p for p, _ in bm25], cfg.bm25_weight)], cfg.rrf_k, cid)
    res.candidates["fused"] = [{"chunk_id": cid[p], "rrf": round(s, 5)} for p, s in fused[:10]]
    pool = fused[: max(cfg.rerank_top_n * 3, 10)]
    rerank_scores: dict[int, float] = {}
    order = [p for p, _ in pool]
    if cfg.rerank and reranker is not None:
        texts = [f"{bundle.chunks[p].section}\n{bundle.chunks[p].text}" for p in order]
        try:
            for p, s in zip(order, reranker.score(query, texts)):
                rerank_scores[p] = s
            by_rerank = sorted(order, key=lambda p: (-round(rerank_scores[p], 6), cid[p]))
            if cfg.rerank_mode == "override":
                order = by_rerank
            else:  # blend: RRF over [hybrid order, cross-encoder order]
                order = [p for p, _ in rrf_fuse([(order, 1.0), (by_rerank, 1.0)], cfg.rrf_k, cid)]
            res.candidates["reranked"] = [{"chunk_id": cid[p], "score": round(rerank_scores[p], 3)} for p in order[:10]]
        except Exception as exc:  # reranker failure degrades to RRF order, never silently
            res.notes.append(f"reranker failed ({type(exc).__name__}); using RRF order")
    elif cfg.rerank:
        res.notes.append("reranker unavailable; using RRF order")
    final = order[: cfg.rerank_top_n]
    if filters.compare_versions:  # make sure every version of the targeted document is represented
        have = {(bundle.chunks[p].doc_id, bundle.chunks[p].version) for p in final}
        for p, _ in fused:
            key = (bundle.chunks[p].doc_id, bundle.chunks[p].version)
            if key not in have and any(bundle.chunks[q].doc_id == key[0] for q in final):
                final.append(p)
                have.add(key)

    rrf_map = dict(fused)
    seen_parents: set[str] = set()
    used = 0
    for p in final:
        c = bundle.chunks[p]
        parent = bundle.parents.get(c.parent_id)
        expand = c.kind == "table_rows" and parent is not None
        if expand and c.parent_id in seen_parents:
            continue
        text = parent.text if expand else c.text
        toks = parent.token_count if expand else c.token_count
        if res.evidence and used + toks > cfg.context_token_budget:
            res.notes.append(f"context budget reached; dropped {cid[p]}")
            continue
        seen_parents.add(c.parent_id)
        used += toks
        res.evidence.append(Evidence(c.chunk_id, c.doc_id, c.doc_key, c.version, c.status, c.doc_type, c.section, c.kind,
                                     text, c.text, c.parent_id, toks, dscore.get(p), bscore.get(p), rrf_map.get(p, 0.0),
                                     rerank_scores.get(p)))
    return res
