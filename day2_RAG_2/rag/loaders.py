"""PDF / DOCX -> ordered list of structural blocks (heading / paragraph / table)."""
from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Block:
    text: str
    page: int | None
    kind: str  # "heading" | "para" | "table"


@dataclass
class ParsedDoc:
    name: str
    blocks: list[Block]
    n_pages: int
    n_chars: int
    warnings: list[str] = field(default_factory=list)


_PAGE_NO = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
_NUMBERED = re.compile(r"^(\d+(\.\d+){0,3}\.?|[IVX]+\.|[A-Z]\.)\s+[A-Z]")
_SMALL = {"a", "an", "and", "of", "the", "in", "for", "to", "with", "on", "or", "by", "vs", "at"}


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or len(s.split()) > 12:
        return False
    if s.endswith((".", ",", ";")) and not _NUMBERED.match(s):
        return False
    if _NUMBERED.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 4 and s.isupper():
        return True
    words = [w for w in s.split() if w[0].isalpha()]
    if 2 <= len(words) <= 8 and len(s) <= 60 and not any(c.isdigit() for c in s):
        return all(w[0].isupper() or w.lower() in _SMALL for w in words)
    return False


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def load_pdf(name: str, data: bytes) -> ParsedDoc:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        if not reader.decrypt(""):
            raise ValueError(f"{name}: PDF is password-protected.")
    pages = [(p.extract_text() or "") for p in reader.pages]
    n_pages = len(pages)

    # Strip running headers/footers: short lines repeated on >= half of the pages.
    drop: set[str] = set()
    if n_pages >= 4:
        counts: Counter[str] = Counter()
        for txt in pages:
            counts.update({_norm_line(l) for l in txt.splitlines() if 0 < len(l.strip()) < 100})
        drop = {l for l, c in counts.items() if c / n_pages >= 0.5}

    blocks: list[Block] = []
    for pno, txt in enumerate(pages, start=1):
        buf: list[str] = []

        def flush() -> None:
            if buf:
                blocks.append(Block(" ".join(buf).strip(), pno, "para"))
                buf.clear()

        for raw in txt.splitlines():
            line = raw.strip()
            if not line:
                flush()
                continue
            if _PAGE_NO.match(line) or _norm_line(line) in drop:
                continue
            if is_heading(line):
                flush()
                blocks.append(Block(line, pno, "heading"))
            elif buf and buf[-1].endswith("-") and line[:1].islower():
                buf[-1] = buf[-1][:-1] + line  # de-hyphenate across line breaks
            else:
                buf.append(line)
        flush()

    n_chars = sum(len(b.text) for b in blocks)
    warnings = []
    if n_pages and n_chars / n_pages < 200:
        warnings.append("Very little extractable text - this looks like a scanned PDF. "
                        "OCR it first (e.g. ocrmypdf) or the content will be missing.")
    return ParsedDoc(name, blocks, n_pages, n_chars, warnings)


def load_docx(name: str, data: bytes) -> ParsedDoc:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    blocks: list[Block] = []
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name if item.style is not None else "") or ""
            if style.startswith("Heading") or style == "Title":
                blocks.append(Block(text, None, "heading"))
            else:
                blocks.append(Block(text, None, "para"))
        elif isinstance(item, Table):
            rows = []
            for row in item.rows:
                cells: list[str] = []
                for c in row.cells:
                    t = c.text.strip().replace("\n", " ")
                    if not cells or cells[-1] != t:  # merged cells repeat
                        cells.append(t)
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block("\n".join(rows), None, "table"))
    n_chars = sum(len(b.text) for b in blocks)
    warnings = [] if n_chars else ["No text found in document."]
    return ParsedDoc(name, blocks, 0, n_chars, warnings)


def load_file(name: str, data: bytes) -> ParsedDoc:
    lower = name.lower()
    if lower.endswith(".pdf"):
        return load_pdf(name, data)
    if lower.endswith(".docx"):
        return load_docx(name, data)
    if lower.endswith(".doc"):
        raise ValueError(f"{name}: legacy .doc is not supported - save it as .docx.")
    raise ValueError(f"{name}: unsupported file type.")
