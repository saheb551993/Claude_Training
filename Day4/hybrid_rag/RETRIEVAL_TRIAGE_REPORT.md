# Retrieval Triage Report

Method: the `retrieval-triage` agent (`.claude/agents/retrieval-triage.md`) failed with an OpenRouter 402 (insufficient credits) and produced no output. This report is from the same procedure run by hand with local scripts (scratch store, no API calls). All numbers are retrieval-only.

## Summary
The biggest bottleneck was not a hyperparameter. It was (1) a golden set too small to discriminate (14 Qs over 11 chunks: every sweep was identical) and (2) chunks that lost their document title, so "Plan Gold" vs "Plan Silver" could not be told apart. Fusion/BM25/top-k settings are within noise on this data and were left unchanged.

## Golden set audit
| Issue | Evidence | Fix |
|---|---|---|
| Too small, saturated | 14 Qs (12 in scope), Recall@5 = 1.0 in every mode; all sweeps flat | Expanded to 47 Qs (39 in scope, 8 out-of-scope incl. 4 near-miss) |
| No categories | could not see where it failed | Added `cat` field and per-category metrics in `eval/run_eval.py` |
| No distractors | one plan only | Added Plan Silver policy and same-question-different-plan cases |
| No typos/paraphrase/synonym/multi-hop | none | Added each (3 typo, 2 paraphrase, 2 synonym, 1 multi-hop) |
| Ambiguous label | "How much is the lisinopril copay?" matches Gold ($5) and Silver ($25) | Question now says "on Plan Gold" |
| Weak matching | `expect` is a substring | Kept; documented. Still a limitation |
| Emergency recall n=1 | single query | Now 5 phrasings |

## Baseline (old 14-Q set, 11 chunks) vs final (47-Q set, 25 chunks)
| Mode | Old R@5 / MRR | Final R@1 | Final R@5 | Final MRR | Latency |
|---|---|---|---|---|---|
| Vector only | 1.0 / 0.938 | 0.974 | 1.000 | 0.987 | 71 ms |
| Keyword only | 1.0 / 0.944 | 0.923 | 0.974 | 0.949 | 0.1 ms |
| Hybrid | 1.0 / 0.938 | 0.974 | 1.000 | 0.987 | 72 ms |
| Hybrid + rerank | 1.0 / 0.944 | 0.974 | 1.000 | 0.987 | 2186 ms |

Abstention: 100% correct refusals (8/8), 0% false refusals (0/39). Remaining non-top-1: "Are flu shots free?" (rank 2; the services FAQ chunk about flu shots outranks the coverage chunk).

## Hyperparameter sweeps (hybrid, 39 in-scope Qs)
One question = 0.026 recall, so differences of one question are noise.
| Parameter | Values tried | Result |
|---|---|---|
| rrf_k | 10, 30, 60, 100 | identical |
| weight_bm25 | 0.5, 1, 1.5, 2 | 0.5 and 1 best; 1.5 and 2 lose one question (R@1 0.949) |
| weight_dense | 0.5, 1, 1.5, 2 | flat |
| graph_boost | 0 to 0.04 | flat (MRR 0.955 vs 0.952 at 0, noise) |
| top_k_dense | 5, 10, 30 | flat |
| bm25 k1, b | 0.9-2.0, 0.3-0.9 | identical |
Conclusion: keep defaults. Re-sweep when the corpus is at least a few hundred chunks.

## Failure diagnosis and fixes applied
| Problem | Cause | Fix | Effect |
|---|---|---|---|
| "Does Plan Gold cover ER visits?" rank 4; "ER coverage... Silver" rank 2 | Chunks lacked the document title, so plan names were missing from the text; "ER" not in corpus | Prepend document title as breadcrumb to every chunk (`src/chunking.py`); abbreviation/lay-term expansion (`src/tokenization.py` `expand_query`, used in `src/retrieval.py`) | Hybrid R@1 0.923 to 0.974; MRR 0.952 to 0.987 |
| Heading "Imaging" became `[ID]` | PII regex `policy\s*#...` matched across newlines | Same-line only, requires a digit (`src/ingest.py`) | Heading text intact |
| "Who do I email about my bill?" wrongly refused | Reranker scored the correct chunk 0.022 (short factual text) | Do not abstain when the top hit is rank 1 in both vector and keyword search (`src/agent.py` `_lexical_agreement`) | False refusals 0/39 |
| Eval too slow without credits | answer generation in eval | `eval/run_eval.py --fast` | Retrieval-only run |

## Remaining recommendations
1. Top up OpenRouter credits, then run the full eval (answers, fact coverage, load test) and the registered `retrieval-triage` agent.
2. Grow the corpus and golden set (hundreds of chunks, 100+ questions) before tuning fusion weights or graph boost.
3. Replace substring `expect` with chunk-id labels so a correct answer in a different chunk is not scored as a miss.
4. The reranker adds about 2 s per query for no ranking gain on this data. Keep it for abstention, but consider a smaller reranker or scoring only the top 5.
5. "Are flu shots free?" needs the coverage chunk to mention flu shots more directly, or a larger candidate pool.

## Caveats
Corpus and questions are synthetic and small. Results are one run on CPU. Test suite: 42 passed.
