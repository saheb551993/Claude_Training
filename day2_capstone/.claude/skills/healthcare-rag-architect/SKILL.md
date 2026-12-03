---
name: healthcare-rag-architect
description: Use when building or modifying any of the 6 RAG stages (normalize, chunk, embed, index, retrieve+rerank, generate+validate), the corpus, prompts or config. Enforces chunk overlap 10-15%, table/protocol integrity, L2 vector normalization, citation grounding and deterministic abstention when top dense similarity is below 0.40.
---

# healthcare-rag-architect

Rules in `rules/*.yaml` (enforced by `review/rules_engine.py`). Intent below.

## Stage invariants
1. **Normalize:** NFKC, whitespace, unit/abbreviation normalization, synonym canonicalization from
   `data/synonyms/clinical_synonyms.yaml`. Missing/invalid synonym map FAILS CLOSED (index build refuses).
2. **Chunk:** prose chunks ~350 tokens with **10-15% overlap** (default 12%). Dosage tables, exclusion
   criteria and batch tolerance tables are **atomic** (never split, exempt from overlap). A table larger than
   the embedder limit is embedded as row groups with the header repeated and a shared `table_id`; retrieval
   expands to the full table through the parent link.
3. **Embed:** local embedder, vectors **L2-normalized** (norm = 1.0 +/- 1e-6). BM25 tokens built alongside.
4. **Index:** vector store + BM25 + metadata (doc_id, doc_type, version, status, product, section, table_id).
   Index metadata records embedder id/dim, config hash, corpus manifest hash, rules/prompt versions;
   a mismatch marks the index stale and disables chat until rebuilt.
5. **Retrieve + rerank:** BM25 + dense, RRF (k=60) with stable tie-breaks (score desc, then chunk_id asc),
   metadata filters from triage, cross-encoder rerank. **Abstain deterministically when the top dense
   cosine similarity is < 0.40** (no LLM call, "insufficient evidence"). In BM25-only fallback the dense
   threshold does not apply; a re-based BM25 threshold does, and the trace shows the degraded mode.
6. **Generate + validate:** temperature 0; Pydantic v2 output; citations per section from the retrieved set;
   numbers/doses verbatim in cited chunks; disclaimer appended by code; G1-G10 validators; regenerate once, then refuse.

## Determinism
Same query + same index + same config => identical retrieval and trace (timings excepted).
Superseded document versions are excluded by default; if effective and superseded versions differ,
report both with citations and do not reconcile.

## When invoked
Re-read before editing `src/healthrag/stages/*`, `config.py`, `prompts/*` or corpus files; afterwards run
`python -m pytest tests -q` and `python -m review.run_audit`.
