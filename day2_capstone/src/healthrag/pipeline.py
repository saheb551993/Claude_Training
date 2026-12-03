"""Offline build orchestrator (stages 1-4). Returns the loaded index and a PipelineTrace for the X-Ray tab."""
from __future__ import annotations

import hashlib
from pathlib import Path

from healthrag.config import PipelineConfig
from healthrag.stages.chunk import chunk_corpus, count_tokens
from healthrag.stages.embed import Embedder, embed_chunks, load_embedder
from healthrag.stages.index import IndexBundle, build_index, load_index
from healthrag.stages.normalize import SynonymMap, corpus_hash, load_corpus
from healthrag.trace import PipelineTrace, stage

PREVIEW_CHARS = 700


def build_offline(cfg: PipelineConfig, corpus_dir: Path, synonyms_path: Path, index_dir: Path,
                  embedder: Embedder | None | str = "auto") -> tuple[IndexBundle, PipelineTrace]:
    """embedder: 'auto' loads cfg.embed.model_name (degrading to BM25-only on failure), None forces BM25-only,
    or pass an Embedder instance (tests)."""
    problems = cfg.validate()
    if problems:
        raise ValueError("invalid config: " + "; ".join(problems))
    trace = PipelineTrace(kind="offline_build", config_hash=cfg.index_hash())
    degraded: list[str] = []

    with stage(trace, "1_normalize") as st:
        synonyms = SynonymMap.load(synonyms_path)  # fails closed
        docs = load_corpus(corpus_dir, cfg.normalize)  # manifest verified, fails closed
        chash = corpus_hash(corpus_dir)
        st.summary = {"documents": len(docs), "synonym_groups": len(synonyms.groups), "corpus_hash": chash[:12]}
        st.data["documents"] = [
            {"doc_key": d.doc_key, "status": d.status, "chars": len(d.body), "preview": d.body[:PREVIEW_CHARS],
             "synonym_terms_added": synonyms.expand_terms(d.body)[:12]} for d in docs]

    with stage(trace, "2_chunk") as st:
        chunks, parents = chunk_corpus(docs, cfg.chunk)
        kinds: dict[str, int] = {}
        for c in chunks:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        st.summary = {"chunks": len(chunks), "parents": len(parents), "by_kind": kinds,
                      "size_tokens": cfg.chunk.size_tokens, "overlap_pct": cfg.chunk.overlap_pct}
        st.data["chunks"] = [{"chunk_id": c.chunk_id, "kind": c.kind, "section": c.section, "tokens": c.token_count,
                              "char_start": c.char_start, "char_end": c.char_end,
                              "overlap_prev_tokens": c.overlap_prev_tokens, "parent_id": c.parent_id,
                              "table_id": c.table_id, "preview": c.text[:200]} for c in chunks]

    with stage(trace, "3_embed") as st:
        if embedder == "auto":
            try:
                embedder = load_embedder(cfg.embed)
            except Exception as exc:
                embedder = None
                st.degrade(f"embedder unavailable ({type(exc).__name__}); BM25-only retrieval")
                degraded.append("Dense retrieval unavailable (BM25-only)")
        emb = embed_chunks(chunks, embedder, synonyms, cfg.embed)
        st.summary = {"embedder": emb.model_id, "vector_dim": emb.dim, "l2_normalize": cfg.embed.l2_normalize,
                      "max_norm_error": round(emb.max_norm_error, 9), "bm25_vocab": len({t for ts in emb.bm25_tokens for t in ts})}
        st.data["token_counts"] = [{"chunk_id": c.chunk_id, "chunk_tokens": c.token_count,
                                   "search_text_tokens": count_tokens(t),
                                   "embedder_tokens": (emb.embedder_tokens[i] if emb.embedder_tokens else None),
                                   "bm25_terms": len(emb.bm25_tokens[i])} for i, (c, t) in enumerate(zip(chunks, emb.search_texts))]

    with stage(trace, "4_index") as st:
        meta = build_index(chunks, parents, emb, cfg, chash, synonyms.sha256, index_dir, degraded)
        bundle = load_index(index_dir, cfg)
        st.summary = {"backend": meta.backend, "chunks_indexed": meta.n_chunks,
                      "store_count": bundle.store.count() if bundle.store else 0,
                      "index_hash": meta.index_hash[:12]}
        if meta.degraded:
            st.status = "degraded"
            st.notes.extend(meta.degraded)
        st.data["payload"] = bundle.store.payload(12) if bundle.store else []
        st.data["meta"] = meta.__dict__

    trace.versions = {"corpus": chash[:16], "synonyms": synonyms.sha256[:16], "index": meta.index_hash[:16],
                      "embedder": meta.embedder_id}
    trace.outcome = "degraded" if degraded else "built"
    trace.badges = list(degraded)
    return bundle, trace


def query_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
