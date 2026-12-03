"""Document parsing, chunking and retrieval for the RAG chatbot."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

CHUNK_WORDS = 220
CHUNK_OVERLAP = 40


@dataclass
class Chunk:
    source: str      # file name
    location: str    # "page 3" / "section 2"
    text: str


def _pdf_sections(data: bytes) -> list[tuple[str, str]]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        # Many "encrypted" PDFs only have an owner password; try an empty user password.
        if not reader.decrypt(""):
            raise ValueError("PDF is password protected.")
    return [(f"page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]


def _docx_sections(data: bytes) -> list[tuple[str, str]]:
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # Word has no fixed pages; group into ~"sections" of 30 blocks so citations stay useful.
    step = 30
    return [(f"section {i // step + 1}", "\n".join(parts[i:i + step])) for i in range(0, len(parts), step)]


def extract_sections(filename: str, data: bytes) -> list[tuple[str, str]]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return _pdf_sections(data)
    if name.endswith(".docx"):
        return _docx_sections(data)
    raise ValueError("Unsupported file type (use .pdf or .docx).")


def chunk_text(text: str) -> list[str]:
    words = re.sub(r"\s+", " ", text).split(" ")
    words = [w for w in words if w]
    if not words:
        return []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), step)]


def file_chunks(filename: str, data: bytes) -> list[Chunk]:
    chunks: list[Chunk] = []
    for location, text in extract_sections(filename, data):
        for piece in chunk_text(text):
            chunks.append(Chunk(filename, location, piece))
    return chunks


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Index:
    """TF-IDF index over all chunks. Local, no embedding API or model download needed."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vectorizer = None
        self.matrix = None
        if chunks:
            self.vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), sublinear_tf=True
            )
            try:
                self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)
            except ValueError:  # empty vocabulary (e.g. scanned PDF with no text)
                self.vectorizer = None

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if self.vectorizer is None or not query.strip():
            return []
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        top = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]
