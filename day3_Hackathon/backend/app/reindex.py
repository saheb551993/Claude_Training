"""Background re-index: builds a new index in a temp folder, then swaps it in; the old index keeps serving until then."""
import os
import shutil
import threading
import time

from app.config import get_settings
from app.runtime import get_runtime

FILES = ("vectors.npy", "chunks.json", "graph.json", "node2vec.json", "index_meta.json")
_LOCK = threading.Lock()
_STATE = {"status": "idle", "step": "", "progress": 0.0, "message": "", "started": None, "finished": None, "chunk_size": None, "chunk_overlap": None}


def status() -> dict:
    with _LOCK:
        return dict(_STATE)


def _set(**kw):
    with _LOCK:
        _STATE.update(kw)


def start() -> dict:
    with _LOCK:
        if _STATE["status"] == "running":
            raise RuntimeError("A re-index is already running")
        rt = get_runtime()
        _STATE.update(status="running", step="Starting", progress=0.0, message="", started=time.time(), finished=None,
                      chunk_size=rt.chunk_size, chunk_overlap=rt.chunk_overlap)
    threading.Thread(target=_run, args=(rt.chunk_size, rt.chunk_overlap), daemon=True).start()
    return status()


def _run(chunk_size: int, overlap: int):
    from app.engines_common import get_index
    from app.indexer import build_index
    index_dir = get_settings().index_dir
    tmp = index_dir.parent / "index_build"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        build_index(tmp, chunk_size, overlap, progress=lambda step, frac: _set(step=step, progress=round(frac, 3)))
        for name in FILES:  # swap in; the cached old Index object keeps serving until the cache is cleared below
            os.replace(tmp / name, index_dir / name)
        get_index.cache_clear()
        _set(status="done", step="Done", progress=1.0, finished=time.time(),
             message=f"New index active (chunk size {chunk_size}, overlap {overlap}).")
    except Exception as e:
        _set(status="error", finished=time.time(), message=f"Re-index failed, the previous index is still in use: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
