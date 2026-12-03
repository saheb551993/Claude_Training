"""Stage 3 - Embedding & tokenization.

* Local embedder (sentence-transformers) producing L2-normalized vectors (cosine == dot product).
* BM25 tokens built alongside.  Search text = context header + original text + synonym terms
  (the original text is kept untouched for display/citation/verbatim validation).
* HashingEmbedder is a deterministic, dependency-free embedder used by tests; it is NOT a production fallback
  (the production fallback for a missing embedder is BM25-only retrieval).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from healthrag.config import EmbedConfig
from healthrag.stages.chunk import Chunk
from healthrag.stages.normalize import SynonymMap

_BM25_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    toks = _BM25_TOKEN.findall(text.lower())
    out = list(toks)
    for t in toks:  # also index sub-parts of IDs/ranges so "VX-200" matches "vx" and "200"
        if any(c in t for c in ".-/"):
            out.extend(x for x in re.split(r"[.\-/]", t) if x)
    return out


STOPWORDS = frozenset("""a an the of in on at to for from by with and or but not no nor so as is are was were be been being am do does did
doing have has had having it its this that these those there here what which who whom whose when where why how can could
should would will shall may might must i me my we our you your he she they them their his her him than then also into
about over under per via any all some each other such only own same too very just more most less least say says said tell
give show list summarize summarise provide describe""".split())


def bm25_query_tokens(text: str) -> list[str]:
    """Content-bearing query tokens (stopwords removed) for BM25 ranking and the lexical-support guard."""
    toks = [t for t in bm25_tokenize(text) if t not in STOPWORDS]
    return toks or bm25_tokenize(text)


class Embedder(Protocol):
    model_id: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...
    def encode_query(self, texts: list[str]) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


def l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic signed feature-hashing embedder (tests only)."""

    def __init__(self, dim: int = 256):
        self.model_id = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = bm25_tokenize(text)
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def encode(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def count_tokens(self, text: str) -> int:
        return len(bm25_tokenize(text))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import kept lazy

        self.model_id = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.eval()
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.max_seq_length = int(self._model.max_seq_length)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(
            self._model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                               normalize_embeddings=False, show_progress_bar=False),
            dtype=np.float32,
        )

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def encode_query(self, texts: list[str]) -> np.ndarray:
        prefix = self.QUERY_PREFIX if "bge" in self.model_id.lower() else ""
        return self.encode([prefix + t for t in texts])

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer.encode(text, add_special_tokens=True))


def load_embedder(cfg: EmbedConfig) -> Embedder:
    """Raises on failure; the caller degrades to BM25-only retrieval (never silently)."""
    return SentenceTransformerEmbedder(cfg.model_name, cfg.batch_size)


def search_text_for(chunk: Chunk, synonyms: SynonymMap | None) -> str:
    header = f"{chunk.doc_id} {chunk.title} | {chunk.section}"
    extra = " ".join(synonyms.expand_terms(chunk.text)) if synonyms else ""
    return f"{header}\n{chunk.text}" + (f"\n{extra}" if extra else "")


@dataclass
class EmbeddingResult:
    vectors: np.ndarray  # (n, dim) float32, L2-normalized when cfg.l2_normalize
    search_texts: list[str]
    bm25_tokens: list[list[str]]
    embedder_tokens: list[int]  # token counts under the embedder tokenizer
    model_id: str
    dim: int
    max_norm_error: float


def embed_chunks(chunks: list[Chunk], embedder: Embedder | None, synonyms: SynonymMap | None,
                 cfg: EmbedConfig) -> EmbeddingResult:
    texts = [search_text_for(c, synonyms) for c in chunks]
    tokens = [bm25_tokenize(t) for t in texts]
    if embedder is None:  # BM25-only degraded mode
        return EmbeddingResult(np.zeros((len(chunks), 0), np.float32), texts, tokens, [], "none", 0, 0.0)
    vecs = embedder.encode(texts)
    if cfg.l2_normalize:
        vecs = l2_normalize(vecs)
    norms = np.linalg.norm(vecs, axis=1) if len(vecs) else np.array([1.0])
    err = float(np.max(np.abs(norms - 1.0))) if cfg.l2_normalize else 0.0
    if cfg.l2_normalize and err > 1e-5:
        raise ValueError(f"L2 normalization invariant violated (max |norm-1| = {err:.2e})")
    return EmbeddingResult(vecs, texts, tokens, [embedder.count_tokens(t) for t in texts],
                           embedder.model_id, int(vecs.shape[1]) if len(vecs) else embedder.dim, err)
