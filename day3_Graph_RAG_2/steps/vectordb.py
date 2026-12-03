"""Step 6 - Vector DB: persistent Chroma collection (cosine)."""
import chromadb

from config import CHROMA_DIR, COLLECTION


def _client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    return _client().get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def rebuild_collection(chunks, embeddings):
    cl = _client()
    try:
        cl.delete_collection(COLLECTION)
    except Exception:
        pass
    col = cl.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    if chunks:
        col.add(ids=[c["id"] for c in chunks], embeddings=embeddings.tolist(),
                documents=[c["text"] for c in chunks],
                metadatas=[{"source": c["source"], "section": c["section"], "n_tokens": c.get("n_tokens", 0)} for c in chunks])
    return col
