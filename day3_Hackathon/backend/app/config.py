"""Central configuration: secrets from .env, hyperparameters as typed defaults."""
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PracticeArea(str, Enum):
    TAX = "tax"
    GRC = "grc"
    DEALS = "deals"


class EngineName(str, Enum):
    STANDARD = "standard"
    HYDE = "hyde"
    GRAPH = "graph"


class Hyperparameters(BaseModel):
    """The 4 configurable hyperparameters from the spec (section 4)."""

    chunk_size: int = Field(600, gt=0, description="Chunk size in tokens (bge-m3 tokenizer)")
    chunk_overlap: int = Field(60, ge=0, description="Chunk overlap in tokens")
    hyde_passages: int = Field(3, ge=1, le=10, description="Multi-HyDE passage count (N)")
    hop_radius: int = Field(2, ge=1, le=5, description="Graph traversal hop radius (k)")
    rrf_k: int = Field(60, ge=1, description="Reciprocal Rank Fusion constant (alpha)")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "anthropic/claude-sonnet-5.5"

    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    index_dir: Path = PROJECT_ROOT / "data" / "index"

    hyper: Hyperparameters = Hyperparameters()


def get_settings() -> Settings:
    return Settings()
