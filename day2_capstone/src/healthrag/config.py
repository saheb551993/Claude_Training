"""Pipeline configuration. The UI edits these dataclasses; stages never read widgets.

Invariants (checked by review/static_checks.config_invariants): overlap 10-15%, L2 normalize,
abstain threshold 0.40, temperature 0, max_iterations <= 5, breaker threshold 2.
The snapshot/hash NEVER contains secrets (there is no key field in any config).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

RULES_VERSION = "1.1.0"
# Model policy (user requirement): the ONLY LLM allowed anywhere (triage, generation, judge) is Claude Sonnet 5.5.
# Slug verified against the live OpenRouter catalog. NOTE: this model does not accept `temperature` or `seed` on
# OpenRouter, so temperature=0 cannot be enforced by parameter; determinism then rests on rules + validators.
SONNET = "anthropic/claude-sonnet-5.5"
ALLOWED_MODELS = (SONNET,)
PIPELINE_VERSION = "0.1.0"


@dataclass
class NormalizeConfig:
    nfkc: bool = True
    collapse_whitespace: bool = True
    expand_synonyms: bool = True


@dataclass
class ChunkConfig:
    size_tokens: int = 350
    overlap_pct: float = 12.0  # invariant: 10-15
    tables_atomic: bool = True
    max_chunk_tokens: int = 480  # hard cap for any indexed chunk (embedder limit is 512 wordpieces)
    atomic_lists: bool = True


@dataclass
class EmbedConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    l2_normalize: bool = True
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    batch_size: int = 32


@dataclass
class IndexConfig:
    backend: str = "chroma"  # chroma | faiss (fallback)
    persist_dir: str = "data/index"
    collection: str = "healthrag"


@dataclass
class RetrieveConfig:
    top_k_dense: int = 20
    top_k_bm25: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    # OFF by default: on the 33 retrievable golden queries, no-rerank = 33/33, blend = 32/33, override = 31/33.
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_top_n: int = 5
    # "blend": fuse the cross-encoder ranking INTO the hybrid RRF ranking (can reorder, cannot bury a strong hybrid hit).
    # "override": the cross-encoder alone orders the pool. Measured on the golden set, override dropped 2/33 queries
    # because ms-marco rerankers score pipe-table chunks very low; blend is the default.
    rerank_mode: str = "blend"
    abstain_threshold: float = 0.40  # applies to top DENSE cosine similarity
    # Second deterministic guard (calibrated on the golden set with bge-small: unrelated query top-cos 0.438,
    # lowest relevant 0.648): abstain when NO allowed chunk shares a content term with the query AND the top
    # dense cosine is below this floor. Semantic-only matches above it still pass.
    semantic_floor: float = 0.55
    bm25_abstain_score: float = 1.0  # re-based threshold used only in BM25-only fallback
    context_token_budget: int = 3000
    exclude_superseded: bool = True


@dataclass
class GenerateConfig:
    model: str = SONNET
    temperature: float = 0.0
    seed: int = 7
    max_tokens: int = 1200
    regenerate_once: bool = True
    judge: bool = False
    strict_validators: bool = True


@dataclass
class TriageConfig:
    model: str = SONNET
    temperature: float = 0.0
    seed: int = 7
    use_llm: bool = True
    llm_retries: int = 1
    max_iterations: int = 5
    breaker_threshold: int = 2
    min_confidence: float = 0.55


@dataclass
class NetworkConfig:
    timeout_s: float = 30.0
    max_retries: int = 4
    backoff_base_s: float = 1.0
    backoff_cap_s: float = 16.0
    backoff_jitter: float = 0.25


@dataclass
class PipelineConfig:
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    retrieve: RetrieveConfig = field(default_factory=RetrieveConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)
    triage: TriageConfig = field(default_factory=TriageConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)

    def snapshot(self) -> dict:
        return asdict(self)

    def hash(self, sections: tuple[str, ...] | None = None) -> str:
        snap = self.snapshot()
        if sections:
            snap = {k: snap[k] for k in sections}
        return hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()

    def index_hash(self) -> str:
        """Hash of everything that shapes the built index (offline stages 1-4)."""
        return self.hash(("normalize", "chunk", "embed"))

    def validate(self) -> list[str]:
        problems = []
        if not 10.0 <= self.chunk.overlap_pct <= 15.0:
            problems.append("chunk.overlap_pct must be within 10-15")
        if self.chunk.size_tokens < 50 or self.chunk.size_tokens > self.chunk.max_chunk_tokens:
            problems.append("chunk.size_tokens must be >= 50 and <= max_chunk_tokens")
        if not self.embed.l2_normalize:
            problems.append("embed.l2_normalize must stay True (cosine = dot product)")
        if self.triage.max_iterations > 5 or self.triage.max_iterations < 1:
            problems.append("triage.max_iterations must be 1..5")
        if self.generate.temperature != 0 or self.triage.temperature != 0:
            problems.append("temperature must be 0 (determinism)")
        for label, m in (("triage", self.triage.model), ("generate", self.generate.model)):
            if m not in ALLOWED_MODELS:
                problems.append(f"{label}.model must be one of {list(ALLOWED_MODELS)} (policy: Sonnet 5.5 only)")
        if not 0.40 <= self.retrieve.abstain_threshold <= 1.0:
            problems.append("retrieve.abstain_threshold must be within 0.40..1.0 (mandated invariant: abstain below 0.40)")
        if not self.generate.strict_validators:
            problems.append("generate.strict_validators must stay True")
        return problems


def default_config() -> PipelineConfig:
    return PipelineConfig()
