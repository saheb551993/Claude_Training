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

def load_test(agent, queries, users=(1, 4, 8), reps=3, use_llm=False):
    """Concurrent users each fire queries. Reports queries/sec, first-token latency (when LLM on),
    time-to-evidence (retrieval+rerank) and LLM output tokens/sec."""
    out, jobs_all, errors = {}, list(queries) * reps, []
    def one(q):
        t0 = time.perf_counter(); prep = agent.prepare(q)
        t_ev = (time.perf_counter() - t0) * 1000; ttft, ntok = None, 0
        if use_llm and not prep["message"]:
            try:
                for _ in agent.stream(prep):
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
