"""Domain models for VerifAI."""

from __future__ import annotations

from enum import Enum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Label(str, Enum):
    """Verification verdict labels.
    
    Maps SciFact labels to domain enum:
    - SUPPORT: evidence supports the claim
    - CONTRADICT: evidence contradicts the claim
    - NEI: Not Enough Info (no evidence found)
    """
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    NEI = "NEI"

    @classmethod
    def from_string(cls, value: str) -> Self:
        """Map dataset label strings to domain enum.
        
        Handles both canonical names and dataset variants.
        """
        mapping = {
            "SUPPORT": cls.SUPPORT,
            "CONTRADICT": cls.CONTRADICT,
            "NEI": cls.NEI,
            "NO INFO": cls.NEI,  # Dataset variant
        }
        normalized = value.upper().strip()
        if normalized not in mapping:
            raise LabelMappingError(f"Unknown label: {value}")
        return mapping[normalized]


class Evidence(BaseModel):
    """A piece of evidence: sentences from a specific abstract.
    
    Used for both gold evidence (relevance_score=0.0) and retrieved evidence.
    An empty sentence_indices tuple indicates abstract-level retrieval.
    """
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    
    doc_id: int = Field(ge=0, description="Abstract document ID")
    sentence_indices: tuple[int, ...] = Field(
        description="Sentence indices within the abstract (empty for abstract-level)"
    )
    relevance_score: float = Field(
        default=0.0, description="Retrieval relevance score (unbounded)"
    )

    @field_validator("sentence_indices")
    @classmethod
    def validate_sentence_indices(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if any(idx < 0 for idx in v):
            raise ValueError("sentence_indices must be non-negative")
        return tuple(sorted(set(v)))  # Remove duplicates and sort


class Claim(BaseModel):
    """A scientific claim to be verified."""
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    
    id: int = Field(ge=0, description="Unique claim identifier")
    text: str = Field(min_length=1, description="Claim text")
    cited_doc_ids: tuple[int, ...] = Field(description="IDs of cited abstracts")
    label: Label = Field(description="Ground truth verification label")
    evidence: tuple[Evidence, ...] = Field(
        default_factory=tuple, description="Gold evidence"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Claim text cannot be empty or whitespace")
        return v


class Abstract(BaseModel):
    """A scientific abstract from the corpus."""
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    
    doc_id: int = Field(ge=0, description="Unique document identifier")
    title: str = Field(min_length=1, description="Abstract title")
    sentences: tuple[str, ...] = Field(description="Abstract sentences in order")

    @field_validator("sentences")
    @classmethod
    def validate_sentences(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v:
            raise ValueError("Abstract must have at least one sentence")
        return v


class Verdict(BaseModel):
    """The result of verifying a claim against evidence."""
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    
    claim_id: int = Field(ge=0, description="ID of the verified claim")
    label: Label = Field(description="Predicted verification label")
    confidence: float = Field(ge=0.0, le=1.0, description="Prediction confidence (0-1)")
    evidence: tuple[Evidence, ...] = Field(
        default_factory=tuple, description="Evidence used"
    )


# Import at end to avoid circular imports
from verifai.core.errors import LabelMappingError  # noqa: E402