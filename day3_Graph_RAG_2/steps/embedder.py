"""Step 4 - Embedding (also hosts the shared model/tokenizer used by Step 3)."""
import os
from functools import lru_cache

import numpy as np

from config import EMBED_MODEL, QUERY_PREFIX

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(EMBED_MODEL, local_files_only=True)
    except Exception:
        return SentenceTransformer(EMBED_MODEL)


def get_tokenizer():
    return get_model().tokenizer


def embed_texts(texts: list[str]) -> np.ndarray:
    return get_model().encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def embed_query(q: str) -> np.ndarray:
    return get_model().encode([QUERY_PREFIX + q], normalize_embeddings=True, show_progress_bar=False)[0]
