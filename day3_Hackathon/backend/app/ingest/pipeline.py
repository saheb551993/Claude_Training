"""Ingestion pipeline (spec Step 1): files -> LangChain Documents with strict provenance metadata."""
import hashlib
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

from langchain_core.documents import Document

from app.config import PracticeArea, get_settings
from app.ingest.loaders import load_file

REQUIRED_METADATA = (
    "doc_id", "source_file", "title", "practice_area", "doc_type", "authority",
    "issue_date", "effective_date", "amendment_type", "synthetic", "sha256", "loader", "ingested_at",
)

_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December")
_DATE = re.compile(rf"(\d{{1,2}})\s+({_MONTHS})\s+(\d{{4}})")
_EFFECTIVE = re.compile(rf"(?:effective|effect)[^.\n]{{0,40}}?{_DATE.pattern}", re.IGNORECASE)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _to_iso(match: re.Match, offset: int = 0) -> str:
    day, month, year = match.group(1 + offset), match.group(2 + offset), match.group(3 + offset)
    return datetime.strptime(f"{day} {month.title()} {year}", "%d %B %Y").date().isoformat()


def infer_effective_date(text: str) -> str:
    """Best-effort effective date for uploaded files: first date after 'effective'/'with effect from'."""
    m = _EFFECTIVE.search(text)
    return _to_iso(m) if m else ""


def infer_amendment_type(text: str) -> str:
    t = text.lower()
    if "retrospective" in t:
        return "retrospective_clarification" if "clarif" in t else "retrospective"
    if "prospective" in t:
        return "prospective"
    return "unknown"


def load_manifest(corpus_dir: Path) -> dict[str, dict]:
    """Manifest keyed by path relative to the corpus dir."""
    data = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    return {d["file"]: d for d in data["documents"]}


def _finalise(meta: dict) -> dict:
    """Vector stores only accept str/int/float/bool: drop None values."""
    return {k: v for k, v in meta.items() if v is not None}


def ingest_file(path: Path, *, practice_area: PracticeArea | str, doc_meta: dict | None = None,
                rel_path: str | None = None) -> list[Document]:
    """Load one file. `doc_meta` (e.g. a manifest entry) overrides inferred document-level metadata."""
    path = Path(path)
    practice_area = PracticeArea(practice_area).value
    loader_name, docs = load_file(path)
    digest = sha256_of(path)
    full_text = "\n".join(d.page_content for d in docs)
    base = {
        "doc_id": f"UP-{digest[:8]}",
        "source_file": rel_path or path.name,
        "title": path.stem.replace("_", " "),
        "practice_area": practice_area,
        "doc_type": "uploaded",
        "authority": "",
        "issue_date": "",
        "effective_date": infer_effective_date(full_text),
        "amendment_type": infer_amendment_type(full_text),
        "synthetic": False,
    }
    if doc_meta:
        base |= {k: v for k, v in doc_meta.items() if k in base and v is not None}
        base["source_file"] = rel_path or doc_meta.get("file", base["source_file"])
        base["synthetic"] = bool(doc_meta.get("synthetic", False))
    base |= {"sha256": digest, "loader": loader_name, "ingested_at": datetime.now(UTC).isoformat(timespec="seconds")}
    for d in docs:
        d.metadata = _finalise(base | d.metadata)
    return docs


def ingest_corpus(corpus_dir: Path | None = None) -> list[Document]:
    """Ingest every document listed in the corpus manifest."""
    corpus_dir = Path(corpus_dir or get_settings().corpus_dir)
    out: list[Document] = []
    for rel, entry in load_manifest(corpus_dir).items():
        out += ingest_file(corpus_dir / rel, practice_area=entry["practice_area"], doc_meta=entry, rel_path=rel)
    return out


def validate_provenance(docs: list[Document]) -> list[str]:
    """Return a list of problems (empty list = all documents carry full provenance)."""
    problems = []
    for i, d in enumerate(docs):
        missing = [k for k in REQUIRED_METADATA if k not in d.metadata]
        if missing:
            problems.append(f"doc[{i}] {d.metadata.get('source_file')}: missing {missing}")
        if not d.page_content.strip():
            problems.append(f"doc[{i}] {d.metadata.get('source_file')}: empty content")
        if d.metadata.get("effective_date") and not _valid_iso(d.metadata["effective_date"]):
            problems.append(f"doc[{i}] {d.metadata.get('source_file')}: bad effective_date")
    return problems


def _valid_iso(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False
