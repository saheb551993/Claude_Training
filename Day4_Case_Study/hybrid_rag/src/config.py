"""Loads config.yaml. Query-time keys can be changed live via update()."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STORE_DIR = ROOT / "store"
CONFIG_PATH = ROOT / "config.yaml"

cfg = yaml.safe_load(CONFIG_PATH.read_text())

# keys safe to change at query time (no re-ingest needed)
LIVE = {
    "retrieval": {"top_k_dense", "top_k_bm25", "rrf_k", "weight_dense", "weight_bm25", "graph_boost"},
    "graph": {"hops"},
    "rerank": {"enabled", "rerank_top_n", "candidate_pool", "min_rerank_score"},
    "generation": {"llm_model", "temperature", "max_tokens"},
}

BOUNDS = {  # (min, max) for live-editable numeric keys
    "top_k_dense": (1, 200), "top_k_bm25": (1, 200), "rrf_k": (1, 1000), "weight_dense": (0, 10),
    "weight_bm25": (0, 10), "graph_boost": (0, 0.1), "rerank_top_n": (1, 20), "candidate_pool": (5, 100), "min_rerank_score": (0.05, 1.0),
    "hops": (1, 3), "temperature": (0, 2), "max_tokens": (16, 4000)}
import threading, re as _re
_lock = threading.RLock()

def _coerce(k, cur, v):
    if isinstance(cur, bool):
        if isinstance(v, str) and v.lower() in ("true", "false"):
            return v.lower() == "true"
        if isinstance(v, bool):
            return v
        raise ValueError(f"{k} must be true/false")
    if isinstance(cur, (int, float)):
        if isinstance(v, bool):
            raise ValueError(f"{k} must be a number")
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be a number")
        if isinstance(cur, int):
            if f != int(f):
                raise ValueError(f"{k} must be an integer")
            f = int(f)
        lo, hi = BOUNDS.get(k, (None, None))
        if lo is not None and not lo <= f <= hi:
            raise ValueError(f"{k} must be between {lo} and {hi}")
        return f
    if not isinstance(v, str) or not _re.fullmatch(r"[\w./:-]{1,100}", v):
        raise ValueError(f"{k} must be a simple model id string")
    return v

def update(patch):
    """Validate then apply {group: {key: value}}. Raises ValueError on bad input; nothing is applied then."""
    if not isinstance(patch, dict):
        raise ValueError("body must be an object")
    staged = []
    for grp, vals in patch.items():
        if grp not in LIVE or not isinstance(vals, dict):
            raise ValueError(f"unknown or invalid group: {grp}")
        for k, v in vals.items():
            if k not in LIVE[grp]:
                raise ValueError(f"{grp}.{k} is not live-editable")
            staged.append((grp, k, _coerce(k, cfg[grp][k], v)))
    with _lock:
        for grp, k, v in staged:
            cfg[grp][k] = v
    return cfg
