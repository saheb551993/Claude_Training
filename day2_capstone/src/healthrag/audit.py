"""Runtime audit trail + token/cost telemetry. Hash-chained JSONL (logs/runtime_audit.jsonl).

Records hold hashes, counts, IDs, scores, versions and config snapshots - NEVER raw queries, answers, PHI or keys.
Failure to write raises AuditWriteError: the engine then shows NO answer (fail closed).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from review.audit_chain import append_entry, verify_chain

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "logs" / "runtime_audit.jsonl"


class AuditWriteError(RuntimeError):
    pass


class RuntimeAudit:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or DEFAULT_PATH)

    def write(self, record: dict) -> dict:
        try:
            return append_entry(self.path, {"event": "query", **record})
        except Exception as exc:
            raise AuditWriteError(f"audit write failed ({type(exc).__name__})") from exc

    def verify(self) -> tuple[bool, int | None, int]:
        return verify_chain(self.path)

    def read(self, limit: int | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows[-limit:] if limit else rows

    def telemetry(self) -> dict:
        rows = [r for r in self.read() if r.get("event") == "query"]
        prompt = sum(r.get("tokens", {}).get("prompt", 0) for r in rows)
        completion = sum(r.get("tokens", {}).get("completion", 0) for r in rows)
        cost = sum(r.get("cost_usd", 0.0) for r in rows)
        by_model: dict[str, dict] = {}
        for r in rows:
            for m, u in (r.get("by_model") or {}).items():
                d = by_model.setdefault(m, {"calls": 0, "prompt": 0, "completion": 0, "cost_usd": 0.0})
                d["calls"] += u.get("calls", 0)
                d["prompt"] += u.get("prompt", 0)
                d["completion"] += u.get("completion", 0)
                d["cost_usd"] += u.get("cost_usd", 0.0)
        return {"queries": len(rows), "prompt_tokens": prompt, "completion_tokens": completion,
                "cost_usd": round(cost, 6), "by_model": by_model}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
