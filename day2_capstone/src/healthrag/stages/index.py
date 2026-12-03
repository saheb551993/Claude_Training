"""Stage 4 - Indexing.

Persisted index = vector store (Chroma, FAISS fallback) + BM25 tokens + chunk/parent records + metadata.
Ranking is exact: the store returns the full ranking and scores are recomputed from the in-memory
L2-normalized vectors (cosine == dot product), with stable tie-breaks (score desc, chunk_id asc).
Index metadata stores every hash that shapes an answer so a mismatch marks the index STALE.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from healthrag.config import PIPELINE_VERSION, RULES_VERSION, PipelineConfig
from healthrag.stages.chunk import Chunk, Parent
from healthrag.stages.embed import EmbeddingResult


# ----------------------------------------------------------------------- vector stores
class ChromaStore:
    name = "chroma"

    def __init__(self, path: Path, collection: str, create: bool):
        import chromadb

        self._client = chromadb.PersistentClient(path=str(path))
        if create:
            try:
                self._client.delete_collection(collection)
            except Exception:  # collection may not exist yet
                self._noop = True
            self._col = self._client.create_collection(collection, metadata={"hnsw:space": "cosine"})
        else:
            self._col = self._client.get_collection(collection)

    def add(self, ids: list[str], vectors: np.ndarray, metadatas: list[dict], documents: list[str]) -> None:
        step = 128
        for i in range(0, len(ids), step):
            self._col.add(ids=ids[i:i + step], embeddings=vectors[i:i + step].tolist(),
                          metadatas=metadatas[i:i + step], documents=documents[i:i + step])

    def ranking(self, qvec: np.ndarray, n: int) -> list[str]:
        res = self._col.query(query_embeddings=[qvec.tolist()], n_results=n)
        return list(res["ids"][0])

    def count(self) -> int:
        return int(self._col.count())

    def payload(self, limit: int) -> list[dict]:
        got = self._col.get(limit=limit, include=["documents", "metadatas", "embeddings"])
        out = []
        for i, cid in enumerate(got["ids"]):
            emb = np.asarray(got["embeddings"][i], dtype=np.float32)
            out.append({"id": cid, "metadata": got["metadatas"][i], "document": got["documents"][i][:160],
                        "embedding_dim": int(emb.shape[0]), "embedding_head": [round(float(x), 4) for x in emb[:6]],
                        "embedding_norm": round(float(np.linalg.norm(emb)), 6)})
        return sorted(out, key=lambda r: r["id"])


class FaissStore:
    name = "faiss"

    def __init__(self, path: Path, collection: str, create: bool):
        import faiss

        self._faiss = faiss
        self._file = path / f"{collection}.faiss"
        self._ids: list[str] = []
        self._index = None
        if not create:
            self._index = faiss.read_index(str(self._file))
            self._ids = json.loads((path / f"{collection}.ids.json").read_text())
        self._path, self._collection = path, collection
        self._vectors: np.ndarray | None = None

    def add(self, ids, vectors, metadatas, documents) -> None:
        self._index = self._faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self._ids = list(ids)
        self._vectors = vectors
        self._path.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(self._file))
        (self._path / f"{self._collection}.ids.json").write_text(json.dumps(self._ids))

    def ranking(self, qvec: np.ndarray, n: int) -> list[str]:
        _, idx = self._index.search(np.ascontiguousarray(qvec[None, :], dtype=np.float32), min(n, len(self._ids)))
        return [self._ids[i] for i in idx[0] if i >= 0]

    def count(self) -> int:
        return len(self._ids)

    def payload(self, limit: int) -> list[dict]:
        return []


STORES = {"chroma": ChromaStore, "faiss": FaissStore}


# ----------------------------------------------------------------------- metadata
@dataclass
class IndexMeta:
    backend: str
    embedder_id: str
    dim: int
    n_chunks: int
    n_parents: int
    index_hash: str
    corpus_hash: str
    synonyms_sha256: str
    rules_version: str
    pipeline_version: str
    l2_normalize: bool
    bm25_only: bool
    built_at: str
    max_norm_error: float = 0.0
    degraded: list[str] = field(default_factory=list)


def stale_reasons(meta: IndexMeta, cfg: PipelineConfig, corpus_hash: str, synonyms_sha256: str,
                  embedder_id: str | None) -> list[str]:
    reasons = []
    if meta.index_hash != cfg.index_hash():
        reasons.append("stage 1-3 config changed since the index was built")
    if meta.corpus_hash != corpus_hash:
        reasons.append("corpus manifest hash changed")
    if meta.synonyms_sha256 != synonyms_sha256:
        reasons.append("synonym map changed")
    if embedder_id is not None and not meta.bm25_only and meta.embedder_id != embedder_id:
        reasons.append(f"embedder changed ({meta.embedder_id} -> {embedder_id})")
    if meta.rules_version != RULES_VERSION:
        reasons.append("rules version changed")
    return reasons


# ----------------------------------------------------------------------- bundle
@dataclass
class IndexBundle:
    meta: IndexMeta
    chunks: list[Chunk]
    parents: dict[str, Parent]
    vectors: np.ndarray
    search_texts: list[str]
    bm25_tokens: list[list[str]]
    store: object | None
    bm25: BM25Okapi
    pos: dict[str, int] = field(default_factory=dict)

    def dense_search(self, qvec: np.ndarray, allowed: np.ndarray | None, k: int) -> list[tuple[int, float]]:
        """Exact cosine ranking over allowed positions; stable tie-break by chunk_id."""
        if self.meta.bm25_only or self.store is None:
            return []
        order = self.store.ranking(qvec, len(self.chunks))  # full ranking from the store
        cand = [self.pos[i] for i in order if allowed is None or allowed[self.pos[i]]]
        scored = [(p, float(self.vectors[p] @ qvec)) for p in cand]
        scored.sort(key=lambda t: (-round(t[1], 7), self.chunks[t[0]].chunk_id))
        return scored[:k]

    def bm25_search(self, qtokens: list[str], allowed: np.ndarray | None, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(qtokens)
        cand = [(i, float(scores[i])) for i in range(len(self.chunks)) if (allowed is None or allowed[i]) and scores[i] > 0]
        cand.sort(key=lambda t: (-round(t[1], 7), self.chunks[t[0]].chunk_id))
        return cand[:k]

    def close(self) -> None:
        self.store = None


def _meta_of(c: Chunk) -> dict:
    return {"doc_id": c.doc_id, "doc_type": c.doc_type, "version": c.version, "status": c.status, "lot": c.lot,
            "section": c.section, "kind": c.kind, "parent_id": c.parent_id, "table_id": c.table_id,
            "product_codes": ",".join(c.product_codes), "title": c.title}


def build_index(chunks: list[Chunk], parents: dict[str, Parent], emb: EmbeddingResult, cfg: PipelineConfig,
                corpus_hash: str, synonyms_sha256: str, index_dir: Path, degraded: list[str] | None = None,
                ) -> IndexMeta:
    index_dir = Path(index_dir)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)
    bm25_only = emb.dim == 0
    backend = "none" if bm25_only else cfg.index.backend
    notes = list(degraded or [])
    if not bm25_only:
        try:
            store = STORES[backend](index_dir / backend, cfg.index.collection, create=True)
            (index_dir / backend).mkdir(parents=True, exist_ok=True)
            store.add([c.chunk_id for c in chunks], emb.vectors, [_meta_of(c) for c in chunks], [c.text for c in chunks])
        except Exception as exc:
            if backend == "faiss":
                raise
            notes.append(f"{backend} unavailable ({type(exc).__name__}); fell back to faiss")
            backend = "faiss"
            shutil.rmtree(index_dir / "chroma", ignore_errors=True)
            store = FaissStore(index_dir / "faiss", cfg.index.collection, create=True)
            store.add([c.chunk_id for c in chunks], emb.vectors, [_meta_of(c) for c in chunks], [c.text for c in chunks])
        np.save(index_dir / "vectors.npy", emb.vectors)
    meta = IndexMeta(
        backend=backend, embedder_id=emb.model_id, dim=emb.dim, n_chunks=len(chunks), n_parents=len(parents),
        index_hash=cfg.index_hash(), corpus_hash=corpus_hash, synonyms_sha256=synonyms_sha256,
        rules_version=RULES_VERSION, pipeline_version=PIPELINE_VERSION, l2_normalize=cfg.embed.l2_normalize,
        bm25_only=bm25_only, built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        max_norm_error=emb.max_norm_error, degraded=notes,
    )
    records = {
        "chunks": [c.as_dict() for c in chunks],
        "parents": {k: asdict(v) for k, v in parents.items()},
        "search_texts": emb.search_texts,
        "bm25_tokens": emb.bm25_tokens,
    }
    (index_dir / "records.json").write_text(json.dumps(records), encoding="utf-8")
    (index_dir / "meta.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
    return meta


def load_index(index_dir: Path, cfg: PipelineConfig) -> IndexBundle:
    index_dir = Path(index_dir)
    meta = IndexMeta(**json.loads((index_dir / "meta.json").read_text(encoding="utf-8")))
    rec = json.loads((index_dir / "records.json").read_text(encoding="utf-8"))
    chunks = [Chunk(**c) for c in rec["chunks"]]
    parents = {k: Parent(**v) for k, v in rec["parents"].items()}
    vectors = np.load(index_dir / "vectors.npy") if not meta.bm25_only else np.zeros((len(chunks), 0), np.float32)
    store = None if meta.bm25_only else STORES[meta.backend](index_dir / meta.backend, cfg.index.collection, create=False)
    bm25 = BM25Okapi(rec["bm25_tokens"], k1=cfg.embed.bm25_k1, b=cfg.embed.bm25_b)
    return IndexBundle(meta, chunks, parents, vectors, rec["search_texts"], rec["bm25_tokens"], store, bm25,
                       {c.chunk_id: i for i, c in enumerate(chunks)})


def allowed_mask(bundle: IndexBundle, *, doc_types: set[str] | None = None, doc_ids: set[str] | None = None,
                 product_code: str | None = None, lot: str | None = None, version: str | None = None,
                 exclude_superseded: bool = True) -> np.ndarray:
    mask = np.ones(len(bundle.chunks), dtype=bool)
    for i, c in enumerate(bundle.chunks):
        if doc_types and c.doc_type not in doc_types:
            mask[i] = False
        elif doc_ids and c.doc_id not in doc_ids:
            mask[i] = False
        elif product_code and product_code not in c.product_codes:
            mask[i] = False
        elif lot and c.lot and c.lot != lot:
            mask[i] = False
        elif version is not None:
            mask[i] = c.version == version
        elif exclude_superseded and c.status == "superseded":
            mask[i] = False
    return mask
