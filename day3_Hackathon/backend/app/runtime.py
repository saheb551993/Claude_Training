"""Editable hyperparameters, persisted to data/index/runtime.json and read by the engines on every request."""
import json
import os
import threading
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from app.config import get_settings

_LOCK = threading.Lock()
LIMITS = {  # (min, max) shown in the UI
    "chunk_size": (100, 2000), "chunk_overlap": (0, 500), "hyde_passages": (1, 5), "hop_radius": (1, 4), "rrf_k": (1, 200),
    "top_k_standard": (1, 15), "top_k_hyde": (1, 15), "top_k_graph": (1, 15), "candidate_pool": (5, 30), "max_loops": (0, 3),
}
INDEX_TIME = ("chunk_size", "chunk_overlap")


class Runtime(BaseModel):
    # indexing-time (a change needs a re-index)
    chunk_size: int = Field(600, ge=100, le=2000)
    chunk_overlap: int = Field(60, ge=0, le=500)
    # query-time (applies to the next question)
    hyde_passages: int = Field(3, ge=1, le=5)
    hop_radius: int = Field(2, ge=1, le=4)
    rrf_k: int = Field(60, ge=1, le=200)
    top_k_standard: int = Field(6, ge=1, le=15)
    top_k_hyde: int = Field(6, ge=1, le=15)
    top_k_graph: int = Field(8, ge=1, le=15)
    candidate_pool: int = Field(12, ge=5, le=30)
    max_loops: int = Field(2, ge=0, le=3)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def _file() -> Path:
    return get_settings().index_dir / "runtime.json"


def defaults() -> Runtime:
    return Runtime()


def get_runtime() -> Runtime:
    f = _file()
    if f.exists():
        try:
            return Runtime(**json.loads(f.read_text()))
        except Exception:  # corrupt or invalid file: fall back to the spec defaults rather than breaking queries
            return defaults()
    return defaults()


def set_runtime(patch: dict) -> Runtime:
    """Validate and persist. Raises pydantic.ValidationError on bad values (nothing is written)."""
    with _LOCK:
        merged = Runtime(**(get_runtime().model_dump() | {k: v for k, v in patch.items() if k in Runtime.model_fields}))
        f = _file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged.model_dump(), indent=1))
        os.replace(tmp, f)
        return merged


def read_index_meta() -> dict | None:
    f = get_settings().index_dir / "index_meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def needs_reindex() -> bool:
    meta, rt = read_index_meta(), get_runtime()
    if meta is None:   # index built before this feature existed: assume the spec defaults
        meta = {"chunk_size": 600, "chunk_overlap": 60}
    return (meta["chunk_size"], meta["chunk_overlap"]) != (rt.chunk_size, rt.chunk_overlap)
