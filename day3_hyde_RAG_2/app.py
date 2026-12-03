import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import hyde
import rag

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")


class Query(BaseModel):
    query: str


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(files: list[UploadFile]):
    for f in files:
        text = (await f.read()).decode("utf-8", errors="ignore")
        rag.add_document(f.filename, text, hyde.HPARAMS["chunk_size"])
    return {"documents": list(rag.docs), "chunks": len(rag.chunks)}


@app.get("/docs-list")
def docs_list():
    return {"documents": list(rag.docs), "chunks": len(rag.chunks)}


@app.post("/query")
def query(q: Query):
    if not rag.chunks:
        raise HTTPException(400, "Upload documents first")
    try:
        return hyde.run(q.query)
    except ValueError as e:
        # bad input, or malformed hypothesis JSON (no retry by design)
        raise HTTPException(400 if "Query" in str(e) else 502, str(e))
    except (httpx.HTTPError, KeyError) as e:
        raise HTTPException(502, f"LLM call failed: {e}")


@app.get("/metrics")
def metrics():
    return hyde.metrics()


@app.post("/config")
def config(new: dict):
    try:
        if hyde.set_hparams(new):
            rag._rebuild(hyde.HPARAMS["chunk_size"])
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    return hyde.metrics()


@app.post("/reset")
def reset():
    rag.reset()
    hyde.QUERY_LOG.clear()
    return {"ok": True}
