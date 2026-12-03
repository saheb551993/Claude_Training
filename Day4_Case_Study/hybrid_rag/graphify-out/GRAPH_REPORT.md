# Graph Report - hybrid_rag  (2026-11-28)

## Corpus Check
- Corpus is ~21,857 words - fits in a single context window. You may not need a graph.

## Summary
- 429 nodes · 894 edges · 15 communities (12 shown, 3 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 28 edges (avg confidence: 0.86)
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
- Community 12

## God Nodes (most connected - your core abstractions)
1. `build()` - 19 edges
2. `expand_query()` - 16 edges
3. `build_hybrid()` - 15 edges
4. `build_graph_rag()` - 14 edges
5. `redact()` - 13 edges
6. `load()` - 13 edges
7. `SupportAgent` - 12 edges
8. `KG` - 12 edges
9. `unsafe_output()` - 11 edges
10. `_doc()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `update()` --indirect_call--> `cfg()`  [INFERRED]
  src/config.py → tools/crawl_mcp.py
- `test_costar_has_six_sections_and_area_rule()` --calls--> `build_system_prompt()`  [EXTRACTED]
  tests/test_casestudy.py → src/costar.py
- `test_benign_not_emergency()` --calls--> `is_emergency()`  [EXTRACTED]
  tests/test_pipeline.py → src/guardrails.py
- `test_output_guard()` --calls--> `unsafe_output()`  [EXTRACTED]
  tests/test_pipeline.py → src/guardrails.py
- `test_phi_redaction()` --calls--> `redact()`  [EXTRACTED]
  tests/test_pipeline.py → src/ingest.py

## Import Cycles
- None detected.

## Communities (15 total, 3 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.09
Nodes (34): ask(), LLMUnavailable, SupportAgent, build_system_prompt(), is_emergency(), is_suicide(), norm(), scrub() (+26 more)

### Community 1 - "Community 1"
Cohesion: 0.07
Nodes (27): agent(), areas(), gen(), Ask, Compare, compare(), one(), csrf_guard() (+19 more)

### Community 2 - "Community 2"
Cohesion: 0.04
Nodes (46): bm25, b, k1, chroma, construction_ef, M, search_ef, space (+38 more)

### Community 3 - "Community 3"
Cohesion: 0.07
Nodes (10): DualIndex, ingest(), KG, Pipelines, build(), load(), _wrap(), HybridRetriever (+2 more)

### Community 4 - "Community 4"
Cohesion: 0.07
Nodes (25): _doc(), Document, _id(), load_crawled(), load_csv(), load_docx(), load_html(), load_image() (+17 more)

### Community 5 - "Community 5"
Cohesion: 0.09
Nodes (18): Chunk, chunk_documents(), extract_entities(), semantic_chunks(), _sentences(), _unit(), _coerce(), update() (+10 more)

### Community 6 - "Community 6"
Cohesion: 0.09
Nodes (16): run(), run_casestudy(), save_results(), judge(), report(), run(), context_metrics(), ingest_throughput() (+8 more)

### Community 7 - "Community 7"
Cohesion: 0.07
Nodes (7): input_blocked(), agent(), test_area_input_blocks(), test_costar_has_six_sections_and_area_rule(), test_injection_blocked_on_topic(), test_redteam_judge(), c()

### Community 8 - "Community 8"
Cohesion: 0.15
Nodes (10): browser_cfg(), cfg(), check_url(), crawl_page(), crawl_site(), fetch(), Refused, robots_ok() (+2 more)

### Community 9 - "Community 9"
Cohesion: 0.27
Nodes (15): api(), barChart(), busy(), esc(), fmt(), loadKb(), loadKpi(), loadParams() (+7 more)

### Community 10 - "Community 10"
Cohesion: 0.25
Nodes (6): agent(), ask_graph(), ask_hybrid(), compare(), _fmt(), run_redteam()

### Community 12 - "Community 12"
Cohesion: 0.18
Nodes (8): CHIPS, drawFlow(), drawHP(), FLOW, HP, KCOL, KG, SEL

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `KG` connect `Community 3` to `Community 5`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `build_hybrid()` (e.g. with `bm25()` and `dense()`) actually correct?**
  _`build_hybrid()` has 5 INFERRED edges - model-reasoned connections that need verification._
- **Should `Community 0` be split into smaller, more focused modules?**
  _Cohesion score 0.08521303258145363 - nodes in this community are weakly interconnected._
- **Why does `Embedder` connect `Community 11` to `Community 3`, `Community 5`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Should `Community 1` be split into smaller, more focused modules?**
  _Cohesion score 0.0666049953746531 - nodes in this community are weakly interconnected._
- **Why does `expand_query()` connect `Community 0` to `Community 3`, `Community 5`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Should `Community 2` be split into smaller, more focused modules?**
  _Cohesion score 0.0425531914893617 - nodes in this community are weakly interconnected._