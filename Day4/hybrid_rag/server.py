"""FastAPI backend (127.0.0.1 only) + static custom UI."""
import json, os, time, threading, pathlib
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from collections import deque
from fastapi import Request, HTTPException
from src.guardrails import unsafe_output, GUARD_MSG
from src.agent import LLMUnavailable
from src import pipeline, config

app = FastAPI(title="Healthcare Hybrid RAG")
ROOT = pathlib.Path(__file__).parent
_state = {"agent": None}
_live = {"requests": deque(maxlen=5000), "feedback": {"up": 0, "down": 0}, "escalations": 0, "abstentions": 0}
_lock = threading.Lock()
_t_start = time.time()

def _tps(reqs):
    gen = sum((r["total"] - r["ttft"]) / 1000 for r in reqs if r["ttft"])  # time after first token
    return round(sum(r["tokens"] - 1 for r in reqs if r["ttft"]) / gen, 1) if gen else None  # stream chunks/sec

_init = threading.Lock()
_ADMIN_TOKEN = os.getenv("ADMIN_TOKEN")  # optional; if set, mutating admin endpoints require header X-Admin-Token

def agent():
    with _init:
        if _state["agent"] is None:
            ok = (config.STORE_DIR / "bm25.pkl").exists() and (config.STORE_DIR / "meta.json").exists()
            _state["agent"] = pipeline.load() if ok else pipeline.build()
        return _state["agent"]

@app.middleware("http")
async def csrf_guard(request: Request, call_next):
    """Block cross-site writes to this localhost service: Origin/Host must match, JSON body, optional token."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "cross-origin request blocked"}, status_code=403)
        if request.headers.get("content-type", "").split(";")[0] not in ("application/json", ""):
            return JSONResponse({"detail": "JSON only"}, status_code=415)
        if request.url.path in ADMIN_PATHS and _ADMIN_TOKEN and request.headers.get("x-admin-token") != _ADMIN_TOKEN:
            return JSONResponse({"detail": "admin token required"}, status_code=401)
    return await call_next(request)

ADMIN_PATHS = {"/api/config", "/api/ingest", "/api/eval", "/api/loadtest"}
_admin_busy = threading.Lock()  # one expensive admin job at a time

class Ask(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"

def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

def evidence(hits):
    return [{"source": h["chunk"].source, "text": h["chunk"].text, "dense_rank": h["dense_rank"],
             "bm25_rank": h["bm25_rank"], "graph": h["graph"], "rrf": round(h["rrf"], 4),
             "rerank": None if h["rerank"] is None else round(h["rerank"], 3)} for h in hits]

@app.post("/api/ask")
def ask(body: Ask):
    def gen():
        t0 = time.perf_counter(); a = agent()
        prep = a.prepare(body.query, body.mode)
        t_ev = (time.perf_counter() - t0) * 1000
        yield sse("meta", {"escalated": prep["escalated"], "abstained": prep["abstained"],
                           "evidence": evidence(prep["hits"]), "timings": prep["timings"]})
        ttft, ntok = None, 0
        if prep["message"]:
            yield sse("token", prep["message"])
        else:
            full = []
            try:
                for tok in a.stream(prep):
                    ttft = ttft or (time.perf_counter() - t0) * 1000
                    ntok += 1
                    full.append(tok)
                    yield sse("token", tok)
                if unsafe_output("".join(full)):  # output guard: replace personal diagnosis/dosing advice
                    yield sse("replace", GUARD_MSG)
            except LLMUnavailable as e:
                yield sse("error", "Answer service unavailable (" + str(e)[:60] + "). Retrieved evidence is shown at right.")
        total = (time.perf_counter() - t0) * 1000
        with _lock:
            _live["requests"].append({"total": total, "ttft": ttft, "evidence": t_ev, "tokens": ntok})
            _live["escalations"] += prep["escalated"]; _live["abstentions"] += prep["abstained"]
        yield sse("done", {"total_ms": round(total, 1), "ttft_ms": ttft and round(ttft, 1),
                           "time_to_evidence_ms": round(t_ev, 1)})
    return StreamingResponse(gen(), media_type="text/event-stream")

@app.get("/api/config")
def get_config():
    return {"config": config.cfg, "live": {k: sorted(v) for k, v in config.LIVE.items()}}

@app.put("/api/config")
def put_config(patch: dict):
    try:
        config.update(patch)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"config": config.cfg}

@app.post("/api/ingest")
def ingest():
    if not _admin_busy.acquire(blocking=False):
        raise HTTPException(409, "another admin job is running")
    try:
        with _init:  # queries wait for the swap; build reuses the loaded embedder
            old = _state["agent"]
            _state["agent"] = pipeline.build(emb=old.r.emb if old else None)
    finally:
        _admin_busy.release()
    return {"status": "rebuilt"}

@app.post("/api/feedback")
def feedback(body: dict):
    with _lock:
        _live["feedback"]["up" if body.get("up") else "down"] += 1
    return _live["feedback"]

@app.get("/api/kpis")
def kpis():
    def pct(xs, p):
        xs = sorted(xs); return round(xs[min(len(xs) - 1, int(len(xs) * p))], 1) if xs else None
    with _lock:
        reqs = list(_live["requests"])
    f = ROOT / "eval" / "results.json"
    return {"offline": json.loads(f.read_text()) if f.exists() else None,
            "live": {"n": len(reqs),
                     "latency_p50": pct([r["total"] for r in reqs], .5), "latency_p95": pct([r["total"] for r in reqs], .95),
                     "ttft_p50": pct([r["ttft"] for r in reqs if r["ttft"]], .5),
                     "ttft_p95": pct([r["ttft"] for r in reqs if r["ttft"]], .95),
                     "evidence_p50": pct([r["evidence"] for r in reqs], .5),
                     "queries_per_min": round(len(reqs) / ((time.time() - _t_start) / 60), 2),
                     "tokens_per_sec": _tps(reqs),
                     "escalations": _live["escalations"], "abstentions": _live["abstentions"],
                     "feedback": _live["feedback"]}}

@app.post("/api/eval")
def run_eval():
    if not _admin_busy.acquire(blocking=False):
        raise HTTPException(409, "another admin job is running")
    try:
        import sys; sys.path.insert(0, str(ROOT / "eval"))
        import run_eval as ev
        return ev.save_results(ev.run(agent()))
    finally:
        _admin_busy.release()

@app.post("/api/loadtest")
def loadtest(body: dict = {}):
    from src.metrics import load_test
    users = body.get("users", [1, 4, 8])
    if not (isinstance(users, list) and 1 <= len(users) <= 4 and all(isinstance(u, int) and 1 <= u <= 16 for u in users)):
        raise HTTPException(422, "users must be a list of 1-4 integers between 1 and 16")
    if not _admin_busy.acquire(blocking=False):
        raise HTTPException(409, "another admin job is running")
    import sys; sys.path.insert(0, str(ROOT / "eval"))
    qs = [json.loads(l)["q"] for l in (ROOT / "eval" / "qa_set.jsonl").read_text().splitlines() if l][:8]
    try:
        res = load_test(agent(), qs, users=users, reps=2,
                        use_llm=bool(body.get("llm")) and bool(os.getenv("OPENROUTER_API_KEY")))
    finally:
        _admin_busy.release()
    f = ROOT / "eval" / "results.json"
    import run_eval as ev
    ev.save_results({"load": res})
    return {"load": res}

@app.get("/api/sources")
def sources():
    """Knowledge-base inventory: chunks per source, crawled pages (URL, date) and the crawl allowlist."""
    chunks = agent().r.index.chunks.values()
    by = {}
    for c in chunks:
        d = by.setdefault(c.source, {"source": c.source, "type": c.doc_type, "chunks": 0,
                                     "crawled_at": c.metadata.get("crawled_at") or None})
        d["chunks"] += 1
    rows = sorted(by.values(), key=lambda r: (r["type"] != "web", r["source"]))
    return {"sources": rows, "total_chunks": sum(r["chunks"] for r in rows),
            "allowed_domains": config.cfg.get("crawl", {}).get("allowed_domains", [])}

@app.get("/api/health")
def health():
    import os
    return {"ok": True, "openrouter_key": bool(os.getenv("OPENROUTER_API_KEY"))}

@app.get("/")
def index():
    return FileResponse(ROOT / "ui" / "index.html")

app.mount("/ui", StaticFiles(directory=ROOT / "ui"), name="ui")

if __name__ == "__main__":
    import uvicorn
    import os
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
    print(f"\n>>> Open http://localhost:{port}  (listening on {host})\n", flush=True)
    uvicorn.run(app, host=host, port=port)
