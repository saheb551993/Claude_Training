"""Central configuration: paths, hyperparameters, env."""
import os
from dataclasses import dataclass, asdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

SAMPLE_DIR = ROOT / "data" / "sample"
UPLOAD_DIR = ROOT / "data" / "uploads"
CHROMA_DIR = ROOT / "data" / "chroma"
GRAPH_PATH = ROOT / "data" / "graph.json"
EVAL_PATH = ROOT / "data" / "eval_qa.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512  # BGE-small hard limit
COLLECTION = "tax_chunks"

OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.5")
SOURCES_AS_OF = "FY 2025-26 summary (illustrative sample corpus)"
MIN_RELEVANCE = 0.55  # cosine; below this the bot refuses (out of corpus)


@dataclass
class Hyperparams:
    chunk_size: int = 256            # tokens per chunk
    chunk_overlap: int = 40          # tokens shared between neighbours
    top_k: int = 5                   # chunks retrieved per query
    similarity_threshold: float = 0.60  # cosine cut-off for SIMILAR graph edges

    def dict(self):
        return asdict(self)
