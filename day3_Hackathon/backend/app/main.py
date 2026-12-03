"""FastAPI app. Run from backend/: ../.venv/bin/uvicorn app.main:app --port 8000"""
import json
import logging
import shutil
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.config import PROJECT_ROOT, EngineName, PracticeArea, get_settings
from app.engines import WORKFLOW, run_engine
from app.engines_common import get_index
from app import groundtruth, reindex, telemetry
from app.compare import compare
from app.evaluation import entity_resolution_accuracy, load_last, run_benchmark
from app.runtime import LIMITS, defaults, get_runtime, needs_reindex, read_index_meta, set_runtime
from app.ingest import ingest_file

warnings.filterwarnings("ignore")
log = logging.getLogger("audit")
AUDIT = PROJECT_ROOT / "data" / "index" / "audit.jsonl"
UPLOADS = PROJECT_ROOT / "data" / "uploads"

app = FastAPI(title="PwC India Multi-RAG Benchmark")


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    engine: EngineName = EngineName.GRAPH
    practice_area: PracticeArea = PracticeArea.TAX
    restrict_to_area: bool = False
    disabled_nodes: list[str] = []
    selected_entities: list[str] | None = None
    deselected_edges: list[str] = []   # 'source|relation|target'
    disabled_edges: list[str] = []     # workflow edges 'source>target'


class CompareRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    practice_area: PracticeArea = PracticeArea.TAX
    restrict_to_area: bool = False
    judge: bool = True


def _audit(entry: dict):
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT.open("a") as f:  # question text and source ids only; no secrets
        f.write(json.dumps(entry) + "\n")


@app.get("/api/config")
def config():
    s = get_settings()
    return {"hyper": s.hyper.model_dump(), "llm_model": s.llm_model, "embedding_model": s.embedding_model,
            "embedding_dim": s.embedding_dim}


@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        get_index()
    except FileNotFoundError:
        raise HTTPException(503, "Index not built. Run: cd backend && python -m app.indexer")
    try:
        r = run_engine(req.engine.value, req.question, req.practice_area.value, req.restrict_to_area,
                       req.disabled_nodes, req.selected_entities, req.deselected_edges, req.disabled_edges)
    except Exception as e:
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e
    rec = telemetry.record(req.question, r, req.practice_area.value)
    r["query_id"] = rec["id"]
    r.pop("retrieved", None)
    _audit({"ts": datetime.now(UTC).isoformat(timespec="seconds"), "engine": req.engine.value, "area": req.practice_area.value,
            "question": req.question, "sources": [s["doc_id"] for s in r["sources"]], "timings_ms": r["timings_ms"],
            "usage": r["usage"]})
    return r


def _settings_payload() -> dict:
    return {"runtime": get_runtime().model_dump(), "defaults": defaults().model_dump(), "limits": LIMITS,
            "index": read_index_meta(), "needs_reindex": needs_reindex()}


@app.get("/api/settings")
def settings_get():
    return _settings_payload()


@app.put("/api/settings")
def settings_put(patch: dict[str, int]):
    try:
        set_runtime(patch)
    except ValidationError as e:
        err = e.errors()[0]
        raise HTTPException(422, f"{'.'.join(str(x) for x in err['loc']) or 'settings'}: {err['msg']}") from e
    return _settings_payload()


@app.post("/api/reindex")
def reindex_start():
    try:
        return reindex.start()
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/api/reindex/status")
def reindex_status():
    return reindex.status()


@app.get("/api/telemetry")
def telemetry_get():
    return {**telemetry.snapshot(), "graph_level": {"entity_resolution_accuracy": entity_resolution_accuracy()},
            "settings": get_runtime().model_dump()}


@app.post("/api/compare")
def compare_all(req: CompareRequest):
    try:
        get_index()
    except FileNotFoundError:
        raise HTTPException(503, "Index not built. Run: cd backend && python -m app.indexer")
    return compare(req.question, req.practice_area.value, req.restrict_to_area, req.judge)


class GroundTruthRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    facts: list[str] = []


@app.get("/api/ground-truth")
def ground_truth_get(question: str = ""):
    facts, source = groundtruth.lookup(question) if question.strip() else ([], None)
    return {"facts": facts, "source": source, "saved": groundtruth.saved()}


@app.put("/api/ground-truth")
def ground_truth_put(req: GroundTruthRequest):
    try:
        facts = groundtruth.put(req.question, req.facts)
    except PermissionError as e:
        raise HTTPException(409, str(e)) from e
    return {"facts": facts, "source": "you" if facts else None, "rescored": telemetry.rescore(req.question), "saved": groundtruth.saved()}


@app.get("/api/graph")
def graph():
    try:
        g = get_index().graph
    except FileNotFoundError:
        return {"nodes": [], "edges": []}
    return {"nodes": [{"id": n, "label": n, "type": d.get("type", "Entity"), "degree": g.degree(n)} for n, d in g.nodes(data=True)],
            "edges": [{"source": u, "target": v, "relation": d.get("relation", "")} for u, v, d in g.edges(data=True)]}


@app.get("/api/workflow")
def workflow():
    return WORKFLOW


@app.get("/api/kpis")
def kpis():
    last = load_last()
    return {"summary": last["summary"]} if last else None


@app.get("/api/benchmark/last")
def benchmark_last():
    return load_last()


@app.post("/api/benchmark")
def benchmark():
    return run_benchmark()


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), practice_area: str = Form("tax")):
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in {".pdf", ".docx", ".json", ".csv"}:
        raise HTTPException(400, "Supported types: PDF, DOCX, JSON, CSV")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS / f"{int(time.time())}_{name}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        docs = ingest_file(dest, practice_area=practice_area)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not ingest: {type(e).__name__}: {e}") from e
    return {"message": f"Ingested {len(docs)} units from {name} (doc {docs[0].metadata['doc_id']}). "
                       "Not yet searchable: re-run `python -m app.indexer` to rebuild the index.",
            "units": len(docs), "doc_id": docs[0].metadata["doc_id"]}


app.mount("/vendor", StaticFiles(directory=PROJECT_ROOT / "frontend" / "vendor"), name="vendor")


@app.get("/")
def home():
    return FileResponse(PROJECT_ROOT / "frontend" / "index.html")


@app.exception_handler(Exception)
async def unhandled(_, exc):
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)
