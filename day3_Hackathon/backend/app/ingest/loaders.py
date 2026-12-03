"""Format-specific loaders. Each returns LangChain Documents with *location* metadata only
(page / section / record_id); document-level provenance is added by pipeline.py."""
import csv
import json
import re
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

_WS = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = _WS.sub(" ", text.replace("\r", ""))
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


def load_pdf(path: Path) -> list[Document]:
    """UnstructuredPDFLoader (fast strategy, element mode), regrouped to one Document per page."""
    from langchain_community.document_loaders import UnstructuredPDFLoader

    elements = UnstructuredPDFLoader(str(path), mode="elements", strategy="fast").load()
    pages: dict[int, list[str]] = {}
    for el in elements:
        page = int(el.metadata.get("page_number") or 1)
        pages.setdefault(page, []).append(el.page_content)
    return [
        Document(page_content=clean_text("\n\n".join(parts)), metadata={"page": page})
        for page, parts in sorted(pages.items())
        if clean_text("\n\n".join(parts))
    ]


def _iter_docx_blocks(doc):
    """Yield paragraphs and tables in document order."""
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def load_docx(path: Path) -> list[Document]:
    """One Document per Heading 1 section (clause), so legal clauses are never split across Documents.
    Tables are rendered as pipe-separated rows."""
    doc = DocxDocument(str(path))
    sections: list[tuple[str, list[str]]] = [("Preamble", [])]
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style = block.style.name if block.style is not None else ""
            if style == "Heading 1":
                sections.append((text, [text]))
            elif style == "Title":
                sections[-1][1].append(text)
            elif style.startswith("List"):
                sections[-1][1].append(f"- {text}")
            else:
                sections[-1][1].append(text)
        else:
            rows = [" | ".join(c.text.strip() for c in row.cells) for row in block.rows]
            sections[-1][1].append("\n".join(rows))
    out = []
    for name, parts in sections:
        text = clean_text("\n".join(parts))
        if text:
            out.append(Document(page_content=text, metadata={"section": name}))
    return out


def _record_to_text(record: dict) -> str:
    return "; ".join(f"{k}: {v}" for k, v in record.items() if v not in (None, ""))


def load_json(path: Path) -> list[Document]:
    """Structured table: one Document per record, so each rate/threshold row is independently retrievable."""
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data["records"] if isinstance(data, dict) else data
    title = data.get("title", "") if isinstance(data, dict) else ""
    docs = []
    for i, rec in enumerate(records):
        text = _record_to_text(rec)
        prefix = f"{title}. " if title else ""
        docs.append(Document(page_content=prefix + text,
                             metadata={"record_id": str(rec.get("record_id", f"row-{i + 1}")), "row": i + 1}))
    return docs


def load_csv(path: Path) -> list[Document]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        Document(page_content=_record_to_text(row),
                 metadata={"record_id": str(row.get(next(iter(row)), f"row-{i + 1}")), "row": i + 1})
        for i, row in enumerate(rows)
    ]


LOADERS = {".pdf": load_pdf, ".docx": load_docx, ".json": load_json, ".csv": load_csv}


def load_file(path: Path) -> tuple[str, list[Document]]:
    """Returns (loader_name, documents). Raises ValueError for unsupported extensions."""
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(LOADERS)}")
    return ext.lstrip("."), LOADERS[ext](path)
