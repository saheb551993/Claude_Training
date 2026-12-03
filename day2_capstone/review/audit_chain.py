"""Tamper-evident hash-chained JSONL audit log. Stdlib only.

Each entry carries prev_hash and hash = H(prev_hash + canonical_json(entry without hash)).
H is SHA-256, or HMAC-SHA256 when HEALTHRAG_AUDIT_HMAC_KEY is set (keep that key OUTSIDE logs/: without it an attacker with
write access to the file cannot recompute a valid chain). Set the key BEFORE the first entry; a chain written without a key is
verified without one. For stronger guarantees record head_hash() somewhere external and compare with verify_against_anchor().
Entries never contain file contents or secrets (callers pass metadata only).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # non-POSIX platform: no advisory lock available
    fcntl = None

GENESIS = "0" * 64
BLOCK = 8192


class AuditChainError(RuntimeError):
    """The log exists but its tail cannot be parsed. Writers must fail closed (no answer without an audit record)."""


def _canonical(entry: dict) -> str:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_hash(prev_hash: str, entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    msg = (prev_hash + _canonical(body)).encode("utf-8")
    key = os.environ.get("HEALTHRAG_AUDIT_HMAC_KEY")
    return hmac.new(key.encode("utf-8"), msg, hashlib.sha256).hexdigest() if key else hashlib.sha256(msg).hexdigest()


def _last_line(path: Path) -> str:
    """Last non-empty line, reading backwards in blocks until a COMPLETE line is available (entries may exceed any fixed size)."""
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        pos = fh.tell()
        data = b""
        while pos > 0:
            step = min(BLOCK, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
            lines = [ln for ln in data.split(b"\n") if ln.strip()]
            if pos == 0 or len(lines) >= 2:
                break
        lines = [ln for ln in data.split(b"\n") if ln.strip()]
    return lines[-1].decode("utf-8", errors="replace") if lines else ""


def _last_hash(path: Path) -> str:
    if not path.exists() or path.stat().st_size == 0:
        return GENESIS
    line = _last_line(path)
    try:
        entry = json.loads(line)
        return entry["hash"]
    except (ValueError, KeyError, TypeError) as exc:
        raise AuditChainError("audit log tail is unreadable; refusing to extend the chain") from exc


def append_entry(path: Path, entry: dict) -> dict:
    """Append an entry (adds ts, prev_hash, hash). Exclusive lock around read-tail + write; fsync before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(entry)
    entry.setdefault("ts", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with path.open("a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        prev = _last_hash(path)
        entry["prev_hash"] = prev
        entry["hash"] = compute_hash(prev, entry)
        fh.write(_canonical(entry) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return entry


def verify_chain(path: Path) -> tuple[bool, int | None, int]:
    """Return (ok, first_broken_line_number_or_None, entries_checked). Never raises on malformed lines."""
    if not path.exists():
        return True, None, 0
    prev = GENESIS
    count = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            return False, lineno, count
        if not isinstance(entry, dict) or entry.get("prev_hash") != prev or not isinstance(entry.get("hash"), str) \
                or not hmac.compare_digest(entry["hash"], compute_hash(prev, entry)):
            return False, lineno, count
        prev = entry["hash"]
        count += 1
    return True, None, count


def head_hash(path: Path) -> str:
    """Current chain head (record it outside this machine to detect truncation or a rewritten chain)."""
    try:
        return _last_hash(path)
    except AuditChainError:
        return ""


def verify_against_anchor(path: Path, anchor: str, anchor_count: int | None = None) -> tuple[bool, str]:
    """True if `anchor` is a hash that appears IN the chain (the log has only grown since the anchor was recorded)."""
    anchor = anchor.strip().lower()
    if not anchor:
        return False, "no anchor given"
    if anchor == GENESIS:
        return True, "anchor is the genesis hash"
    ok, line, _ = verify_chain(path)
    if not ok:
        return False, f"chain is broken at line {line}"
    for n, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            if json.loads(ln).get("hash") == anchor:
                return True, f"anchor found at entry {n}; the log has only grown since"
        except ValueError:
            continue
    return False, "anchor hash not found: the log was truncated, replaced or rewritten since it was recorded"
