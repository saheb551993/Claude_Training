"""Per-query telemetry: latency breakdown, faithfulness (scored in the background) and recall when ground truth exists."""
import threading
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from app import groundtruth
from app.evaluation import faithfulness, retrieval_context_recall

_LOCK = threading.Lock()
_HISTORY: deque = deque(maxlen=50)
_POOL = ThreadPoolExecutor(2)


def record(question: str, result: dict, area: str, judge: bool = True) -> dict:
    truth, source = groundtruth.lookup(question)
    rec = {
        "id": uuid.uuid4().hex[:10], "ts": datetime.now(UTC).isoformat(timespec="seconds"), "question": question,
        "engine": result["engine"], "area": area, "timings_ms": result["timings_ms"], "usage": result["usage"],
        "n_sources": len(result["sources"]), "loops": result.get("loops", 0), "seeds": result.get("seeds", []),
        "faithfulness": "pending" if judge else None,
        "rcr": retrieval_context_recall(truth, result["retrieved"]) if truth else None,
        "rcr_basis": source, "output_tokens": result["usage"].get("output_tokens"),
        "_retrieved": list(result["retrieved"]),
    }
    with _LOCK:
        _HISTORY.append(rec)
    if judge:
        _POOL.submit(_score, rec, result["answer"], result["retrieved"])
    return rec


def _score(rec: dict, answer: str, retrieved: list[str]):
    score = faithfulness(answer, retrieved)
    with _LOCK:
        rec["faithfulness"] = score if score is not None else "error"


def rescore(question: str) -> int:
    """Recompute recall for already-answered questions after ground truth was added or removed."""
    truth, source = groundtruth.lookup(question)
    key, n = groundtruth.norm(question), 0
    with _LOCK:
        for rec in _HISTORY:
            if groundtruth.norm(rec["question"]) == key:
                rec["rcr"] = retrieval_context_recall(truth, rec["_retrieved"]) if truth else None
                rec["rcr_basis"] = source if truth else None
                n += 1
    return n


def snapshot() -> dict:
    with _LOCK:
        hist = [{k: v for k, v in r.items() if not k.startswith("_")} for r in _HISTORY]
    return {"last": hist[-1] if hist else None, "history": list(reversed(hist))[:15]}
