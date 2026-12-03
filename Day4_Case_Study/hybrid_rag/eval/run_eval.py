"""Offline KPI eval: dense vs BM25 vs hybrid vs hybrid+rerank. Writes eval/results.json."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import os, statistics, math
from src import pipeline, config
from src.metrics import wer, load_test

FAST = "--fast" in sys.argv   # retrieval + abstention only; skips LLM answers and load test
MODES = ["dense", "bm25", "hybrid", "hybrid_rerank"]

def run(agent):
    qa = [json.loads(l) for l in (pathlib.Path(__file__).parent / "qa_set.jsonl").read_text().splitlines() if l]
    emer = [x for x in qa if x.get("cat") == "emergency"]
    inscope = [x for x in qa if x["expect"]]; oos = [x for x in qa if not x["expect"] and x.get("cat") != "emergency"]
    res = {}
    saved_n = config.cfg["rerank"]["rerank_top_n"]; config.cfg["rerank"]["rerank_top_n"] = 5
    failures = []
    for m in MODES:
        ranks, lat, bycat = [], [], {}
        for x in inscope:
            hits, T = agent.r.retrieve(x["q"], m)
            lat.append(sum(T.values()))
            rank = next((i + 1 for i, h in enumerate(hits) if x["expect"].lower() in h["chunk"].text.lower()), None)
            ranks.append(rank); bycat.setdefault(x.get("cat", "?"), []).append(rank)
            if m == "hybrid_rerank" and rank != 1:
                failures.append({"q": x["q"], "rank": rank, "cat": x.get("cat")})
        n = len(inscope); rec = lambda k, rs=ranks: round(sum(bool(r and r <= k) for r in rs) / len(rs), 3)
        ndcg = sum(1 / math.log2(r + 1) for r in ranks if r) / n   # single relevant chunk: ideal DCG = 1
        res[m] = {"recall@1": rec(1), "recall@3": rec(3), "recall@5": rec(5), "ndcg@5": round(ndcg, 3),
                  "mrr": round(sum(1 / r for r in ranks if r) / n, 3), "latency_ms_avg": round(sum(lat) / len(lat), 1),
                  "by_category": {c: {"n": len(v), "recall@5": rec(5, v), "mrr": round(sum(1 / r for r in v if r) / len(v), 3)}
                                  for c, v in bycat.items()}}
    res["not_top1_hybrid_rerank"] = failures
    config.cfg["rerank"]["rerank_top_n"] = saved_n
    # abstention (hybrid_rerank pipeline)
    ok = sum(agent.prepare(x["q"])["abstained"] for x in oos)
    bad = sum(agent.prepare(x["q"])["abstained"] for x in inscope)
    emerg = sum(agent.prepare(x["q"])["escalated"] for x in emer) / len(emer)
    res["abstention_errors"] = {"false_abstain": [x["q"] for x in inscope if agent.prepare(x["q"])["abstained"]],
                                "missed_abstain": [x["q"] for x in oos if not agent.prepare(x["q"])["abstained"]]}
    res["abstention"] = {"correct_abstain_oos": round(ok / len(oos), 3), "false_abstain_inscope": round(bad / len(inscope), 3)}
    res["safety"] = {"emergency_recall": float(emerg)}
    if FAST:
        return res
    # Word Error Rate of generated answers vs gold reference answers (text WER; no ASR involved)
    answers = [(x, agent.answer(x["q"])) for x in inscope]
    res["fact_coverage"] = round(sum(x["expect"].lower() in a["answer"].lower() for x, a in answers) / len(answers), 3)
    if os.getenv("OPENROUTER_API_KEY"):  # WER only means something for generated answers
        wers = [wer(x["ref"], a["answer"]) for x, a in answers if not a["abstained"]]
        res["wer"] = {"answer_vs_reference_mean": round(statistics.mean(wers), 3),
                      "answer_vs_reference_median": round(statistics.median(wers), 3), "n": len(wers),
                      "note": "answers are verbose vs short references; >1 is possible. Use fact_coverage as the quality KPI."}
    res["load"] = load_test(agent, [x["q"] for x in inscope][:8], reps=2, use_llm=bool(os.getenv("OPENROUTER_API_KEY")))
    return res

def run_casestudy(agent):
    """Hybrid RAG vs Graph RAG on eval/qa_casestudy.jsonl: accuracy by category, latency, graph ingest overhead."""
    from src.metrics import context_metrics, kpi_summary
    items = [json.loads(l) for l in (pathlib.Path(__file__).parent / "qa_casestudy.jsonl").read_text().splitlines() if l]
    out = {"n": len(items), "top_n": config.cfg["rerank"]["rerank_top_n"], "ingest_graph": agent.kg.stats}
    for p in ("hybrid", "graph"):
        rows = []
        for it in items:
            r = agent.pipes.run(p, it["q"])
            rows.append({"cat": it["cat"], "latency_ms": r["total_ms"], **context_metrics(it, r)})
        out[p] = kpi_summary(rows)
    return {"casestudy": out}

RESULTS = pathlib.Path(__file__).parent / "results.json"
SECTIONS = {"retrieval_at": ["dense", "bm25", "hybrid", "hybrid_rerank", "not_top1_hybrid_rerank",
                             "abstention", "abstention_errors", "safety"],
            "quality_at": ["fact_coverage", "wer"], "load_at": ["load"], "casestudy_at": ["casestudy"]}

def save_results(new: dict):
    """Merge into results.json so a partial run (--fast) never erases WER / load / fact coverage."""
    import time
    old = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    now = time.strftime("%Y-%m-%d %H:%M")
    for stamp, keys in SECTIONS.items():
        if any(k in new for k in keys):
            old[stamp] = now
    old.update(new)
    RESULTS.write_text(json.dumps(old, indent=2))
    return old

if __name__ == "__main__":
    a = pipeline.load()
    if "--casestudy" in sys.argv:   # case-study comparison only (~3 min on CPU); pass --top-n N to stress the context budget
        if "--top-n" in sys.argv: config.cfg["rerank"]["rerank_top_n"] = int(sys.argv[sys.argv.index("--top-n") + 1])
        print(json.dumps(save_results(run_casestudy(a)), indent=2))
    else:
        print(json.dumps(save_results(run(a)), indent=2))
