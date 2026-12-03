"""Indexing + retrieval (RAG steps 1-4): ingest, chunk, embed, index.

Module-level global state; in-memory only; single-user. The whole index is
rebuilt on every upload or chunk-size change.
"""
import numpy as np

CHUNK_OVERLAP = 80

docs: dict[str, str] = {}          # filename -> raw text (kept so chunk_size can change)
chunks: list[dict] = []            # {"source": filename, "text": chunk}
_matrix: np.ndarray | None = None  # L2-normalised embeddings, one row per chunk
embedder_name = "none"

_st_model = None
_tfidf = None

try:
    from sentence_transformers import SentenceTransformer
    _st_model = SentenceTransformer("all-MiniLM-L6-v2")
    embedder_name = "MiniLM"
except Exception:  # e.g. offline: silently fall back to TF-IDF
    _st_model = None
    embedder_name = "TF-IDF"


def chunk_text(text: str, size: int) -> list[str]:
    """Step 2: fixed-size character chunks with overlap, preferring to break at whitespace."""
    text = " ".join(text.split())
    overlap = min(CHUNK_OVERLAP, size // 4)
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def _rebuild(chunk_size: int) -> None:
    """Steps 2-4: re-chunk all stored docs, embed, index."""
    global chunks, _matrix, _tfidf
    chunks = [{"source": name, "text": piece}
              for name, text in docs.items()
              for piece in chunk_text(text, chunk_size)]
    if not chunks:
        _matrix = None
        return
    texts = [c["text"] for c in chunks]
    if _st_model is not None:
        _matrix = _normalise(np.asarray(_st_model.encode(texts)))
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        _tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        _matrix = _normalise(_tfidf.fit_transform(texts).toarray())


def add_document(name: str, text: str, chunk_size: int) -> int:
    """Step 1: ingest one document, then rebuild. Returns total chunk count."""
    docs[name] = text
    _rebuild(chunk_size)
    return len(chunks)


def embed(texts: list[str]) -> np.ndarray:
    """Normalised embeddings. TF-IDF mode only works after >= 1 document is added."""
    if _st_model is not None:
        return _normalise(np.asarray(_st_model.encode(texts)))
    if _tfidf is None:
        raise RuntimeError("No documents indexed yet")
    return _normalise(_tfidf.transform(texts).toarray())


def retrieve(vec: np.ndarray, k: int) -> list[dict]:
    """Top-k chunks by cosine similarity to a (normalised) vector."""
    if _matrix is None:
        return []
    v = vec / (np.linalg.norm(vec) or 1)
    sims = _matrix @ v
    idx = np.argsort(-sims)[:k]
    return [{**chunks[i], "similarity": float(sims[i])} for i in idx]


def reset() -> None:
    global _matrix, _tfidf
    docs.clear()
    chunks.clear()
    _matrix = None
    _tfidf = None
