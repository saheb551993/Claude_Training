import io
import numpy as np
from pypdf import PdfReader

_model = None
_tfidf = None
try:
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:  # offline / no model -> TF-IDF fallback
    print("Embedding model unavailable, using TF-IDF:", e)
    from sklearn.feature_extraction.text import TfidfVectorizer

chunks: list[dict] = []   # {text, source}
_matrix = None


def extract_text(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def chunk(text: str, size=500, overlap=100):
    text = " ".join(text.split())
    i = 0
    while i < len(text):
        yield text[i:i + size]
        i += size - overlap


def _rebuild():
    global _matrix, _tfidf
    texts = [c["text"] for c in chunks]
    if not texts:
        _matrix = None
        return
    if _model:
        _matrix = _model.encode(texts, normalize_embeddings=True)
    else:
        _tfidf = TfidfVectorizer(stop_words="english").fit(texts)
        _matrix = _tfidf.transform(texts).toarray()
        _matrix /= (np.linalg.norm(_matrix, axis=1, keepdims=True) + 1e-9)


def add_document(name: str, data: bytes) -> int:
    n = 0
    for t in chunk(extract_text(name, data)):
        if t.strip():
            chunks.append({"text": t, "source": name})
            n += 1
    _rebuild()
    return n


def embed(texts: list[str]) -> np.ndarray:
    if _model:
        return _model.encode(texts, normalize_embeddings=True)
    v = _tfidf.transform(texts).toarray()
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def search(vec: np.ndarray, k=4):
    if _matrix is None:
        return []
    v = vec / (np.linalg.norm(vec) + 1e-9)
    sims = _matrix @ v
    idx = np.argsort(-sims)[:k]
    return [{**chunks[i], "score": float(sims[i])} for i in idx]


def reset():
    global _matrix
    chunks.clear()
    _matrix = None
