from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import rag, hyde

app = FastAPI()


class Q(BaseModel):
    query: str


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(files: list[UploadFile]):
    out = []
    for f in files:
        out.append({"name": f.filename, "chunks": rag.add_document(f.filename, await f.read())})
    return out


@app.get("/docs-list")
def docs():
    names = {}
    for c in rag.chunks:
        names[c["source"]] = names.get(c["source"], 0) + 1
    return [{"name": k, "chunks": v} for k, v in names.items()]


@app.post("/query")
async def query(q: Q):
    if not rag.chunks:
        raise HTTPException(400, "Upload a document first")
    try:
        return await hyde.run(q.query)
    except Exception as e:
        raise HTTPException(502, f"Pipeline error: {e}")


@app.delete("/reset")
def reset():
    rag.reset()
    return {"ok": True}
