# Changelog

## m0-scaffold
- Project scaffold, CLAUDE.md, .gitignore, dependency list.

## m1-governance
- 3 skills with machine-readable rules (22), shared rules engine, hooks (pre_tool_guard, post_tool_audit, prompt_guard), Code-Review Agent, hash-chained dev audit log, git pre-commit hook.

## m2-corpus
- 20 synthetic documents + SHA-256 manifest, 60-group clinical synonym map, PHI and golden-query fixtures.

## m3-offline
- Config, traces, stages 1-4 (atomic tables, exact 12% overlap, L2-normalized bge-small vectors, Chroma/FAISS).

## m4-online
- Redactor, OpenRouter client (verified endpoints), Triage Agent + bounded ReAct, retrieval, generation, validators G1-G10, runtime audit.
- Prompts: triage.v1, synthesis_base.v1, route_*.v1, judge.v1; templates: disclaimer, refusal, greeting.
- Calibration: semantic_floor 0.55 added (0.40 alone does not abstain on an unrelated query); reranker off by default.

## m5-ui
- Streamlit app: sidebar control center + 4 tabs; failure suite (17 cases) and hypothesis-tree diagnostics.

## m6-release (pending live smoke test + container run)
- README, docs/ARCHITECTURE.md, Dockerfile (unbuilt).
