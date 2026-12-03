"""SQLite persistence. Audit rows hold references and statuses only - never report text."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .models import ALLOWED_TRANSITIONS, NEW
from .validation import validate_report

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "tracker.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    ref TEXT PRIMARY KEY,
    report_type TEXT NOT NULL,
    product_name TEXT NOT NULL,
    batch_lot TEXT NOT NULL,
    date_received TEXT NOT NULL,
    reporter_type TEXT NOT NULL,
    description TEXT NOT NULL,
    event_description TEXT,
    event_onset_date TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    report_ref TEXT NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records are append-only'); END;
"""


class ValidationError(Exception):
    def __init__(self, messages: list[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


class StatusError(Exception):
    pass


def connect(db_path=DEFAULT_DB) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _next_ref(conn: sqlite3.Connection, today: str) -> str:
    prefix = f"PSI-{today.replace('-', '')}-"
    n = conn.execute("SELECT COUNT(*) FROM reports WHERE ref LIKE ?", (prefix + "%",)).fetchone()[0]
    return f"{prefix}{n + 1:04d}"


def create_report(conn: sqlite3.Connection, data: dict) -> str:
    """Validate, save and audit in one transaction. Returns the new reference."""
    errors = validate_report(data)
    if errors:
        raise ValidationError(errors)
    now = _now()
    with conn:  # commits on success, rolls back on any error (no partial record)
        conn.execute("BEGIN IMMEDIATE")  # take the write lock before reading the count, so refs cannot collide
        ref = _next_ref(conn, now[:10])
        conn.execute(
            "INSERT INTO reports (ref, report_type, product_name, batch_lot, date_received,"
            " reporter_type, description, event_description, event_onset_date, status, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                ref,
                data["report_type"],
                data["product_name"].strip(),
                data["batch_lot"].strip(),
                data["date_received"].isoformat(),
                data["reporter_type"],
                data["description"].strip(),
                (data.get("event_description") or "").strip() or None,
                data["event_onset_date"].isoformat() if data.get("event_onset_date") else None,
                NEW,
                now,
            ),
        )
        conn.execute(
            "INSERT INTO audit (timestamp, report_ref, action, from_status, to_status)"
            " VALUES (?,?,?,?,?)",
            (now, ref, "CREATED", None, NEW),
        )
    return ref


def list_reports(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM reports ORDER BY created_at DESC, ref DESC").fetchall()


def update_status(conn: sqlite3.Connection, ref: str, new_status: str) -> None:
    """Move a report one step forward; any other change raises StatusError."""
    with conn:
        row = conn.execute("SELECT status FROM reports WHERE ref = ?", (ref,)).fetchone()
        if row is None:
            raise StatusError(f"Report {ref} not found.")
        current = row["status"]
        if ALLOWED_TRANSITIONS.get(current) != new_status:
            raise StatusError(f"Cannot change status from '{current}' to '{new_status}'.")
        conn.execute("UPDATE reports SET status = ? WHERE ref = ?", (new_status, ref))
        conn.execute(
            "INSERT INTO audit (timestamp, report_ref, action, from_status, to_status)"
            " VALUES (?,?,?,?,?)",
            (_now(), ref, "STATUS_CHANGED", current, new_status),
        )


def list_audit(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM audit ORDER BY id DESC").fetchall()
