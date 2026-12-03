# Traceability: spec requirement → implementation

Status: ☐ todo · ◐ in progress · ☑ done

| # | Requirement (spec section) | Where | Status |
|---|---|---|---|
| 1 | CO-STAR prompt + 3 practice-area guardrails (§1) | backend/app/llm.py (tests/test_core.py) | ☑ |
| 2 | Token-count footer on every answer (exact block + deterministic guard) | backend/app/llm.py | ☑ |
| 3 | Step 1 ingestion PDF/DOCX/JSON/CSV + provenance (§2) | backend/app/ingest, tests/test_ingest.py | ☑ |
| 3a | Synthetic sample corpus (13 docs, 3 practice areas, cross-linked) | backend/scripts/corpus_content.py, data/corpus | ☑ |
| 3b | Effective date / amendment type metadata (prospective vs retrospective) | backend/app/ingest/pipeline.py | ☑ |
| 4 | Step 2 chunking 600/60 (bge-m3 tokenizer) + LLM entity-relation extraction | backend/app/indexer.py | ☑ |
| 5 | Step 3 sub-word tokenization + entity normalization (alias table) | backend/app/indexer.py | ☑ |
| 6 | Step 4 embeddings (bge-m3, 1024-d) + Node2Vec-style SVD embeddings (gensim has no py3.14 build) | backend/app/indexer.py | ◐ |
| 7 | Step 5 dual index: dense vectors (exact numpy search, not HNSW) + BM25 + graph adjacency | backend/app/engines_common.py | ◐ |
| 8 | Step 6 hybrid store: numpy files + NetworkX (Chroma not used) | data/index | ◐ |
| 9 | Standard RAG (plain function, not LangGraph) | backend/app/engines.py | ◐ |
| 10 | Multi-HyDE RAG, N=3 (plain function) | backend/app/engines.py | ☑ |
| 11 | Graph RAG LangGraph: k=2, BM25+vector+graph RRF 60, lightweight rerank (no cross-encoder), bounded loop | backend/app/engines.py | ◐ |
| 12 | Tab 1 upload (ingest only; re-index needed) + chat + citations | frontend/index.html, app/main.py | ◐ |
| 13 | Tab 2 3D spherical graph, node + edge select (both filter Graph RAG retrieval) | frontend/index.html | ☑ verified in headless Chrome |
| 14 | Tab 3 workflow canvas (node + edge toggles applied server-side; check>graph edge = loop switch) | frontend/index.html | ☑ verified in headless Chrome |
| 15 | Tab 4 editable hyperparameters (per-engine Top-K, N, k, α, pool, loops, chunk size/overlap with background re-index) + live last-query KPIs | frontend/index.html, app/runtime.py, app/reindex.py, app/telemetry.py | ☑ verified in headless Chrome |
| 16 | Tab 5 comparative benchmark: (A) test-question benchmark with stale-settings banner, (B) compare all 3 engines on one question | frontend/index.html, app/evaluation.py, app/compare.py | ☑ verified in headless Chrome |
| 17 | KPI: Retrieval Context Recall (built-in ground truth for test questions; user-provided facts in Tab 4 otherwise) | backend/app/groundtruth.py, app/evaluation.py | ☑ |
| 18 | KPI: Faithfulness (LLM judge) | backend/app/evaluation.py | ☑ |
| 19 | KPI: Entity-Relation Resolution Accuracy (alias-resolution check, graph only) | backend/app/evaluation.py | ◐ |
| 20 | KPI: End-to-end latency breakdown | backend/app/engines.py | ☑ |
| 21 | Config: 4 hyperparameters | backend/app/config.py | ☑ |
| 22 | LLM connectivity (Sonnet 5.5 via OpenRouter) | backend/scripts/check_llm.py | ☑ |
