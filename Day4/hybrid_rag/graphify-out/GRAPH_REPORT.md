# Graph Report - hybrid_rag  (2026-11-28)

## Corpus Check
- Corpus is ~13,261 words - fits in a single context window. You may not need a graph.

## Summary
- 302 nodes · 581 edges · 12 communities (9 shown, 3 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 10 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Community 0
- Community 1
- Community 2
- Community 3
- Community 4
- Community 5
- Community 6
- Community 7
- Community 8
- Community 9
- Community 10
- Community 11

## God Nodes (most connected - your core abstractions)
1. `build()` - 16 edges
2. `load_test()` - 11 edges
3. `Embedder` - 10 edges
4. `DualIndex` - 10 edges
5. `_doc()` - 10 edges
6. `crawl_site()` - 10 edges
7. `esc()` - 10 edges
8. `SupportAgent` - 9 edges
9. `load()` - 9 edges
10. `check_url()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `ask()` --uses--> `LLMUnavailable`  [INFERRED]
  server.py → src/agent.py
- `update()` --indirect_call--> `cfg()`  [INFERRED]
  src/config.py → tools/crawl_mcp.py
- `run()` --calls--> `load_test()`  [EXTRACTED]
  eval/run_eval.py → src/metrics.py
- `run()` --calls--> `wer()`  [EXTRACTED]
  eval/run_eval.py → src/metrics.py
- `agent()` --calls--> `build()`  [EXTRACTED]
  server.py → src/pipeline.py

## Import Cycles
- None detected.

## Communities (12 total, 3 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.07
Nodes (22): LLMUnavailable, SupportAgent, is_emergency(), is_suicide(), norm(), scrub(), unsafe_output(), redact() (+14 more)

### Community 1 - "Community 1"
Cohesion: 0.04
Nodes (44): bm25, b, k1, chroma, construction_ef, M, search_ef, space (+36 more)

### Community 2 - "Community 2"
Cohesion: 0.08
Nodes (18): agent(), ask(), gen(), Ask, csrf_guard(), evidence(), feedback(), get_config() (+10 more)

### Community 3 - "Community 3"
Cohesion: 0.10
Nodes (7): run(), save_results(), DualIndex, build(), load(), KnowledgeGraph, test_embedder_mismatch_rejected()

### Community 4 - "Community 4"
Cohesion: 0.12
Nodes (14): Chunk, chunk_documents(), extract_entities(), semantic_chunks(), _sentences(), _unit(), _coerce(), update() (+6 more)

### Community 5 - "Community 5"
Cohesion: 0.14
Nodes (10): browser_cfg(), cfg(), check_url(), crawl_page(), crawl_site(), fetch(), Refused, robots_ok() (+2 more)

### Community 6 - "Community 6"
Cohesion: 0.21
Nodes (12): _doc(), Document, _id(), load_crawled(), load_csv(), load_html(), load_image(), load_json() (+4 more)

### Community 7 - "Community 7"
Cohesion: 0.27
Nodes (15): api(), barChart(), busy(), esc(), fmt(), loadKb(), loadKpi(), loadParams() (+7 more)

### Community 8 - "Community 8"
Cohesion: 0.18
Nodes (8): ingest(), ingest_throughput(), load_test(), pct(), wer(), _words(), test_load_test_counts_llm_errors(), test_wer()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Embedder` connect `Community 9` to `Community 3`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.0653061224489796 - nodes in this community are weakly interconnected._
- **Why does `HybridRetriever` connect `Community 11` to `Community 3`, `Community 4`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.044444444444444446 - nodes in this community are weakly interconnected._
- **Should `Community 2` be split into smaller, more focused modules?**
  _Cohesion score 0.07936507936507936 - nodes in this community are weakly interconnected._
- **Should `Community 3` be split into smaller, more focused modules?**
  _Cohesion score 0.10338680926916222 - nodes in this community are weakly interconnected._
- **Should `Community 4` be split into smaller, more focused modules?**
  _Cohesion score 0.11822660098522167 - nodes in this community are weakly interconnected._