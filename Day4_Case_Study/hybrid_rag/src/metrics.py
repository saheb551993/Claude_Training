"""KPI helpers: WER, ingest throughput, concurrent load test (throughput + first-token latency)."""
import re, time
from concurrent.futures import ThreadPoolExecutor

def _words(s):
    return re.sub(r"[^\w$@\s]|(?<=\w)\.(?=\s|$)", " ", s.lower()).split()

def wer(ref: str, hyp: str) -> float:
    """Word Error Rate = (S + D + I) / N via word-level Levenshtein distance."""
    r, h = _words(ref), _words(hyp)
    if not r:
        return float(bool(h))
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(r)

def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 1) if xs else None

def ingest_throughput(build_fn):
    from . import config
    from .ingest import ingest
    t = time.perf_counter(); n_docs = len(ingest(config.DATA_DIR)); agent = build_fn(); dt = time.perf_counter() - t
    n_chunks = len(agent.r.index.chunks)
    return {"seconds": round(dt, 2), "docs_per_min": round(n_docs / dt * 60, 1), "chunks_per_sec": round(n_chunks / dt, 2)}

def load_test(agent, queries, users=(1, 4, 8), reps=3, use_llm=False, pipeline="legacy"):
    """Concurrent users each fire queries. Reports queries/sec, first-token latency (when LLM on),
    time-to-evidence (retrieval+rerank) and LLM output tokens/sec."""
    out, jobs_all, errors = {}, list(queries) * reps, []
    def one(q):
        t0 = time.perf_counter()
        if pipeline == "legacy": prep = agent.prepare(q)
        else: prep = agent.pipes.run(pipeline, q)   # LangGraph pipeline: hybrid | graph
        t_ev = (time.perf_counter() - t0) * 1000; ttft, ntok = None, 0
        if use_llm and not prep.get("message"):
            try:
                for _ in agent.stream(prep, messages=prep.get("messages")):
                    ttft = ttft or (time.perf_counter() - t0) * 1000; ntok += 1
            except Exception:
                errors.append(1)
        return t_ev, ttft, ntok, time.perf_counter() - t0, ttft
    for n in users:
        errors.clear(); t = time.perf_counter()
        with ThreadPoolExecutor(n) as ex:
            res = list(ex.map(one, jobs_all))
        wall = time.perf_counter() - t
        gen_time = sum(r[3] - r[4] / 1000 for r in res if r[2] and r[4])  # time after first token
        out[str(n)] = {"queries_per_sec": round(len(res) / wall, 2),
                       "time_to_evidence_p50_ms": pct([r[0] for r in res], .5),
                       "time_to_evidence_p95_ms": pct([r[0] for r in res], .95),
                       "ttft_p50_ms": pct([r[1] for r in res if r[1]], .5),
                       "ttft_p95_ms": pct([r[1] for r in res if r[1]], .95),
                       "llm_tokens_per_sec": round(sum(r[2] - 1 for r in res if r[2] and r[4]) / gen_time, 1) if gen_time else None,  # stream chunks/sec
                       "llm_errors": len(errors)}
    return out

# ---- case-study comparison metrics (work offline; no LLM needed) ----
def _norm(s): return re.sub(r"\s+", " ", s.lower())

def context_metrics(item, run):
    """item: {expect_all, hops}; run: pipeline state. Retrieval accuracy, multi-hop accuracy, completeness, faithfulness."""
    ctx = _norm(" ".join(h["chunk"].text for h in run["hits"]))
    found = [e for e in item["expect_all"] if _norm(e) in ctx]
    completeness = len(found) / len(item["expect_all"])
    ans = run.get("answer") or ""
    faith = None
    if ans and not ans.startswith("Retrieved evidence"):   # fraction of answer sentences grounded in context words
        cw = set(re.findall(r"\w+", ctx))
        sents = [s for s in re.split(r"(?<=[.!?])\s+", ans) if len(s.split()) > 3]
        ok = sum(len(set(re.findall(r"\w+", s.lower())) & cw) / max(1, len(set(re.findall(r"\w+", s.lower())))) >= 0.6 for s in sents)
        faith = round(ok / len(sents), 3) if sents else None
    return {"completeness": round(completeness, 3), "hit": completeness == 1.0, "multi_hop_ok": completeness == 1.0 and item.get("hops", 1) > 1,
            "faithfulness": faith}

def kpi_summary(rows):
    """rows: [{cat, latency_ms, hit, ...}] -> per-category accuracy + latency percentiles."""
    out = {}
    for cat in sorted({r["cat"] for r in rows}):
        rs = [r for r in rows if r["cat"] == cat]
        out[cat] = {"n": len(rs), "accuracy": round(sum(r["hit"] for r in rs) / len(rs), 3),
                    "completeness": round(sum(r["completeness"] for r in rs) / len(rs), 3),
                    "latency_p50_ms": pct([r["latency_ms"] for r in rs], .5), "latency_p95_ms": pct([r["latency_ms"] for r in rs], .95)}
    return out
