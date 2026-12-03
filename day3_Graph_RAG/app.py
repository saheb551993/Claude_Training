from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import graph_rag as g

@asynccontextmanager
async def lifespan(app):
    await run_in_threadpool(g.bootstrap)
    yield

app = FastAPI(lifespan=lifespan)
S = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=S), name="static")

class Q(BaseModel):
    question: str

@app.get("/")
def index(): return FileResponse(S / "index.html")

@app.get("/health")
def health(): return {"ok": True, "nodes": g.G.number_of_nodes(), "edges": g.G.number_of_edges()}

@app.get("/graph")
def graph(): return g.graph_json()

@app.post("/ask")
def ask(q: Q):
    r = g.ask(q.question)
    return {"answer": r["answer"], "entities": r.get("entities", []), "nodes": r.get("nodes", []),
            "triples": r.get("triples", []), "sources": r.get("sources", [])}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".txt", ".md")):
        raise HTTPException(400, "Only .txt or .md files are supported")
    text = (await file.read()).decode("utf-8", errors="ignore")
    if not text.strip():
        raise HTTPException(400, "Empty file")
    name = Path(file.filename).name
    return await run_in_threadpool(g.index_text, name, text)
