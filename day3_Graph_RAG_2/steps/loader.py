"""Step 1 - Data format: parse files into normalized Documents, redact PII."""
import csv
import io
import json
import re

PII = [
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[REDACTED-PAN]"),
    (re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"), "[REDACTED-GSTIN]"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[REDACTED-AADHAAR]"),
]
SUPPORTED = {".txt", ".md", ".csv", ".json", ".pdf"}


def redact(text: str) -> str:
    # GSTIN first: it contains a PAN
    for pat, rep in (PII[1], PII[0], PII[2]):
        text = pat.sub(rep, text)
    return text


def _sections_md(text):
    """Split markdown/plain text into (section_title, body) by headings."""
    parts, title, buf = [], "Introduction", []
    for line in text.splitlines():
        if line.startswith("#"):
            if "".join(buf).strip():
                parts.append((title, "\n".join(buf).strip()))
            title, buf = line.lstrip("# ").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        parts.append((title, "\n".join(buf).strip()))
    return parts


def load_document(name: str, data: bytes) -> list[dict]:
    """Return a list of section-level documents: {id, source, section, text}."""
    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported format: {name}")
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        secs = [(f"Page {i+1}", (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    elif ext == ".csv":
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8", "ignore"))))
        secs = [(f"Row {i+1}", "; ".join(f"{k}: {v}" for k, v in r.items())) for i, r in enumerate(rows)]
    elif ext == ".json":
        obj = json.loads(data.decode("utf-8", "ignore"))
        items = obj if isinstance(obj, list) else [obj]
        secs = [(f"Item {i+1}", json.dumps(it, ensure_ascii=False)) for i, it in enumerate(items)]
    else:
        secs = _sections_md(data.decode("utf-8", "ignore"))
    docs = []
    for i, (title, body) in enumerate(secs):
        body = redact(body).strip()
        if body:
            docs.append({"id": f"{name}::{i}", "source": name, "section": title, "text": body})
    return docs
