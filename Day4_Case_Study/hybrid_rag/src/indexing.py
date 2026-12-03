"""Step 5: dual indexing - dense (Chroma) + sparse (BM25 over sub-words)."""
import pickle
import chromadb
from rank_bm25 import BM25Okapi
from . import config
from .tokenization import sparse

class DualIndex:
    def __init__(self, store=config.STORE_DIR):
        store.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.client = chromadb.PersistentClient(path=str(store / "chroma"))
        self.bm25, self.ids, self.chunks = None, [], {}

    @staticmethod
    def _hnsw():
        c = config.cfg["chroma"]
        return {"hnsw:space": c["space"], "hnsw:M": c["M"], "hnsw:construction_ef": c["construction_ef"],
                "hnsw:search_ef": c["search_ef"]}

    def build(self, chunks, embeddings, images=None, image_embeddings=None):
        for name in ("text", "image"):
            try: self.client.delete_collection(name)
            except Exception: pass
        col = self.client.create_collection("text", metadata=self._hnsw())
        col.add(ids=[c.id for c in chunks], embeddings=embeddings.tolist(),
                documents=[c.text for c in chunks],
                metadatas=[{"source": c.source, "doc_type": c.doc_type} for c in chunks])
        if images:
            ic = self.client.create_collection("image", metadata={"hnsw:space": "cosine"})
            ic.add(ids=[d.id for d in images], embeddings=image_embeddings.tolist(),
                   documents=[d.text for d in images], metadatas=[{"source": d.source} for d in images])
        self.ids = [c.id for c in chunks]
        self.chunks = {c.id: c for c in chunks}
        self.bm25 = BM25Okapi([sparse(c.text) for c in chunks], k1=config.cfg['bm25']['k1'], b=config.cfg['bm25']['b'])
        import os
        tmp = self.store / "bm25.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump((self.ids, self.chunks, self.bm25), f)
        os.replace(tmp, self.store / "bm25.pkl")  # atomic swap

    def load(self):
        with open(self.store / "bm25.pkl", "rb") as f:
            self.ids, self.chunks, self.bm25 = pickle.load(f)
        return self

    def dense(self, qvec, k, doc_type=None):
        kw = {"where": {"doc_type": doc_type}} if doc_type else {}
        r = self.client.get_collection("text").query(query_embeddings=[qvec.tolist()],
                                                      n_results=min(k, len(self.ids)), **kw)
        return r["ids"][0]

    def sparse(self, query, k, doc_type=None):
        scores = self.bm25.get_scores(sparse(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.ids[i] for i in order if scores[i] > 0
                and (not doc_type or self.chunks[self.ids[i]].doc_type == doc_type)][:k]
