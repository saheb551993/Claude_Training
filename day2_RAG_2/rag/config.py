"""Hyper-parameters, recommendation scoring and KPI targets for the healthcare RAG app."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

OPENROUTER_ANTHROPIC_BASE_URL = "https://openrouter.ai/api"  # SDK appends /v1/messages
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"  # OpenRouter slug for Claude Sonnet 5.5
PRICE_IN_PER_MTOK = 2.00  # USD, Sonnet 5.5 list price (OpenRouter passes through)
PRICE_OUT_PER_MTOK = 10.00


@dataclass
class Params:
    # --- chunking (index time) ---
    child_tokens: int = 256        # retrieval unit; well under the 512-token embedder limit
    child_overlap: int = 40        # ~15 % overlap, sentence-aligned
    parent_tokens: int = 1024      # context window handed to the LLM ("small-to-big")
    min_section_tokens: int = 60   # tiny sections are merged into the next one
    # --- embedding (index time) ---
    embed_model: str = "BAAI/bge-base-en-v1.5"  # 768-d, 512-token, local ONNX
    embed_batch: int = 32
    # --- HNSW index (index time, efSearch is query time) ---
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64
    # --- retrieval (query time) ---
    k_dense: int = 30
    k_bm25: int = 30
    rrf_k: int = 60
    w_dense: float = 1.0
    w_bm25: float = 0.8
    use_rerank: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    top_k: int = 5
    max_context_tokens: int = 6000
    # --- generation (query time) ---
    model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    history_turns: int = 4

    def as_dict(self) -> dict:
        return asdict(self)


INDEX_TIME_FIELDS = (
    "child_tokens", "child_overlap", "parent_tokens", "min_section_tokens",
    "embed_model", "hnsw_m", "hnsw_ef_construction",
)


def index_signature(p: Params) -> tuple:
    return tuple(getattr(p, f) for f in INDEX_TIME_FIELDS)


PARAM_GROUPS: dict[str, list[tuple[str, str]]] = {
    "Chunking": [
        ("child_tokens", "Child chunk size (embedder-tokenizer tokens)"),
        ("child_overlap", "Child overlap (tokens)"),
        ("parent_tokens", "Parent window sent to LLM (tokens)"),
        ("min_section_tokens", "Merge sections smaller than (tokens)"),
    ],
    "Embedding": [("embed_model", "Model"), ("embed_batch", "Batch size")],
    "HNSW index": [
        ("hnsw_m", "M (graph degree)"),
        ("hnsw_ef_construction", "efConstruction"),
        ("hnsw_ef_search", "efSearch"),
    ],
    "Retrieval": [
        ("k_dense", "Dense candidates"),
        ("k_bm25", "BM25 candidates"),
        ("rrf_k", "RRF constant k"),
        ("w_dense", "RRF weight - dense"),
        ("w_bm25", "RRF weight - BM25"),
        ("use_rerank", "Cross-encoder rerank"),
        ("rerank_model", "Reranker"),
        ("rerank_candidates", "Candidates reranked"),
        ("top_k", "Final top-k chunks"),
        ("max_context_tokens", "Max context tokens to LLM"),
    ],
    "Generation": [
        ("model", "LLM (via OpenRouter)"),
        ("max_tokens", "max_tokens"),
        ("history_turns", "Chat turns kept"),
    ],
}

# --------------------------------------------------------------------------------------
# Three recommendations. Scores are the author's engineering judgement on a 0-10 scale
# for a healthcare assistant over mostly-PDF content; they are NOT measured benchmarks.
# --------------------------------------------------------------------------------------
CRITERIA_WEIGHTS = {
    "Retrieval accuracy (clinical PDFs)": 0.30,
    "Faithfulness / citability": 0.20,
    "Privacy & compliance fit": 0.15,
    "Cost": 0.10,
    "Latency": 0.10,
    "Ops simplicity": 0.10,
    "Scalability": 0.05,
}

RECOMMENDATIONS = [
    {
        "name": "R1 - Structure-aware parent/child + hybrid (BM25 + BGE dense) + rerank",
        "chunking": "Structure-aware (headings/tables) -> sentence-packed 256-token child chunks, "
                    "15 % overlap, expanded to a 1024-token parent section at answer time "
                    "(small-to-big). Header/footer stripping, tables kept intact.",
        "tokenization": "Embedder WordPiece tokenizer for exact chunk sizing; clinical-aware "
                        "lexical tokenizer for BM25 (keeps 'hba1c', '5mg', 'beta-blocker').",
        "embedding": "BAAI/bge-base-en-v1.5 (768-d, local, no PHI leaves the host for embedding).",
        "indexing": "HNSW (M=32, efC=200, efS=64, inner product) + BM25 inverted index, "
                    "fused with Reciprocal Rank Fusion, then cross-encoder rerank.",
        "vector_db": "FAISS in-process (this app). Production: self-hosted Qdrant "
                     "(HNSW + payload filters + sparse vectors, on-prem/VPC).",
        "why": "Clinical text is full of exact tokens (drug names, doses, ICD/lab codes) where "
               "BM25 beats dense, and paraphrased concepts where dense wins - hybrid covers both. "
               "Section-aware chunks keep dosing tables and contraindication lists intact, and "
               "local embeddings keep the corpus off third-party services.",
        "scores": [9.2, 9.0, 9.0, 8.5, 7.5, 7.5, 7.5],
    },
    {
        "name": "R2 - Recursive 512-token chunks + MiniLM + Chroma (lightweight baseline)",
        "chunking": "Recursive character splitter, 512 tokens, 50 overlap, no structure awareness.",
        "tokenization": "tiktoken / whitespace approximation.",
        "embedding": "all-MiniLM-L6-v2 (384-d, local).",
        "indexing": "Flat / default HNSW, dense only.",
        "vector_db": "Chroma (embedded).",
        "why": "Fastest to stand up and fully local, but tables split mid-row, no exact-term "
               "matching for drug names/doses, and a small general-domain encoder.",
        "scores": [6.0, 5.5, 9.0, 10.0, 9.5, 9.5, 5.0],
    },
    {
        "name": "R3 - Semantic chunking + OpenAI text-embedding-3-large + managed vector DB",
        "chunking": "Semantic (embedding-similarity breakpoints), 300-800 tokens.",
        "tokenization": "tiktoken cl100k.",
        "embedding": "text-embedding-3-large (3072-d, hosted API).",
        "indexing": "Managed HNSW, dense only (optionally hybrid).",
        "vector_db": "Pinecone / pgvector on a managed cloud.",
        "why": "Strong embeddings and effortless scale, but every chunk of PHI goes to a third "
               "party at ingest time (BAA needed), variable chunk sizes, per-token embedding cost.",
        "scores": [8.0, 7.5, 5.0, 6.0, 8.0, 8.0, 9.5],
    },
]


def total_score(scores: list[float]) -> float:
    return round(sum(s * w for s, w in zip(scores, CRITERIA_WEIGHTS.values())) * 10, 1)


# Targets to validate with a labelled clinical eval set. NOT measured results.
KPI_TARGETS = [
    ("Recall@5 (retrieval)", ">= 0.90"),
    ("MRR@5", ">= 0.80"),
    ("Faithfulness (claims supported by sources)", ">= 0.95"),
    ("Citation precision", ">= 0.90"),
    ("Correct abstention on out-of-corpus questions", ">= 0.90"),
    ("Retrieval latency p95", "< 300 ms"),
    ("Time to first token (Sonnet 5.5)", "< 3 s"),
]

__all__ = [f.name for f in fields(Params)] + [
    "Params", "RECOMMENDATIONS", "CRITERIA_WEIGHTS", "KPI_TARGETS", "total_score",
]
