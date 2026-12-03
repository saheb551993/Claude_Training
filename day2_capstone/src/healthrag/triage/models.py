"""Pydantic v2 schemas for all triage I/O."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Route(str, Enum):
    DIRECT_GREETING = "DIRECT_GREETING"
    RAG_PROTOCOL_LOOKUP = "RAG_PROTOCOL_LOOKUP"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    CLINICAL_BOUNDARY_BLOCK = "CLINICAL_BOUNDARY_BLOCK"


class BlockCategory(str, Enum):
    diagnosis = "diagnosis"
    personalized_treatment = "personalized_treatment"
    causality_judgment = "causality_judgment"
    prompt_injection = "prompt_injection"


class Domain(str, Enum):
    protocol = "protocol"
    medical_info = "medical_info"
    batch_deviation = "batch_deviation"
    regulatory = "regulatory"
    pharmacovigilance = "pharmacovigilance"


class Filters(BaseModel):
    protocol_id: str | None = None
    sop_id: str | None = None
    deviation_id: str | None = None
    batch_lot: str | None = None
    product_code: str | None = None
    trial_phase: str | None = None
    doc_ids: list[str] = Field(default_factory=list)
    version: str | None = None
    compare_versions: bool = False
    include_superseded: bool = False


class SubQuery(BaseModel):
    text: str
    route: Route
    domain: Domain | None = None
    block_category: BlockCategory | None = None
    filters: Filters = Field(default_factory=Filters)
    missing_identifiers: list[str] = Field(default_factory=list)
    source: Literal["rules", "llm", "rules+llm", "failsafe"] = "rules"


class TriageDecision(BaseModel):
    route: Route
    domain: Domain | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    filters: Filters = Field(default_factory=Filters)
    missing_identifiers: list[str] = Field(default_factory=list)
    malformed_identifiers: list[str] = Field(default_factory=list)
    block_category: BlockCategory | None = None
    sub_queries: list[SubQuery] = Field(default_factory=list)
    reason: str = Field(default="", max_length=200)
    source: Literal["rules", "llm", "rules+llm", "failsafe"] = "rules"
    llm_calls: int = 0
    llm_failed: bool = False
    too_large: bool = False

    @field_validator("reason", mode="before")
    @classmethod
    def _trim(cls, v):
        return (v or "")[:200]


class LLMTriageOutput(BaseModel):
    """Strict schema the triage LLM must return."""

    route: Route
    domain: Domain | None = None
    block_category: BlockCategory | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=200)

    @field_validator("reason", mode="before")
    @classmethod
    def _trim(cls, v):
        return (v or "")[:200]
