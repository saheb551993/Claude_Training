"""Step 4: multi-modal embedding (text model + CLIP). Falls back to hashing embedder offline."""
import hashlib
import numpy as np
from . import config

class HashEmbedder:
    """Deterministic offline fallback (bag of word + char-trigram hashes)."""
    dim = 256
    def encode(self, texts, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            t = t.lower()
            for tok in t.split() + [t[j:j+3] for j in range(len(t)-2)]:
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

class Embedder:
    def __init__(self):
        self.fallback = False
        try:
            from sentence_transformers import SentenceTransformer
            self.text = SentenceTransformer(config.cfg['embedding']['text_model'])
        except Exception as e:
            import os
            if os.getenv("ALLOW_HASH_FALLBACK") != "1":
                raise RuntimeError(f"text embedding model failed to load ({type(e).__name__}: {e}). "
                                   "Set ALLOW_HASH_FALLBACK=1 only for offline testing.") from e
            print(f"[embedding] WARNING: using hash fallback ({type(e).__name__})")
            self.text, self.fallback = HashEmbedder(), True
        self.name = "hash-fallback" if self.fallback else config.cfg['embedding']['text_model']
        self.dim = len(self.embed_text(["x"])[0])
        self._img = None

    def embed_text(self, texts):
        return np.asarray(self.text.encode(list(texts), normalize_embeddings=True) if not self.fallback
                          else self.text.encode(list(texts)))

    def embed_query(self, q):
        return self.embed_text([config.cfg['embedding']['query_instruction'] + q])[0]

    def _clip(self):
        if self._img is None:
            from sentence_transformers import SentenceTransformer
            self._img = SentenceTransformer(config.cfg['embedding']['image_model'])
        return self._img

    def embed_images(self, paths):
        from PIL import Image
        return np.asarray(self._clip().encode([Image.open(p) for p in paths], normalize_embeddings=True))

    def embed_text_for_images(self, texts):
        """Text query into CLIP space for cross-modal retrieval."""
        return np.asarray(self._clip().encode(list(texts), normalize_embeddings=True))
