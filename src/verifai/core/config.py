"""Configuration models for VerifAI."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PrepConfig(BaseModel):
    """Text preprocessing configuration.
    
    Controls tokenization, normalization, stopword handling, and n-gram generation.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")
    
    tokenizer: str = Field(default="nltk", description="Tokenizer: whitespace, regex, nltk")
    lowercase: bool = Field(default=True, description="Whether to lowercase tokens")
    normalization: str = Field(default="stem", description="Normalization: none, stem, lemma")
    stopword_handling: str = Field(default="keep", description="Stopwords: keep, remove, protect")
    ngram_range: int = Field(default=2, ge=1, le=2, description="N-gram range: 1 (unigrams) or 2 (unigrams+bigrams)")

    @field_validator("tokenizer")
    @classmethod
    def validate_tokenizer(cls, v: str) -> str:
        valid = {"whitespace", "regex", "nltk"}
        if v not in valid:
            raise ValueError(f"tokenizer must be one of {valid}")
        return v

    @field_validator("normalization")
    @classmethod
    def validate_normalization(cls, v: str) -> str:
        valid = {"none", "stem", "lemma"}
        if v not in valid:
            raise ValueError(f"normalization must be one of {valid}")
        return v

    @field_validator("stopword_handling")
    @classmethod
    def validate_stopword_handling(cls, v: str) -> str:
        valid = {"keep", "remove", "protect"}
        if v not in valid:
            raise ValueError(f"stopword_handling must be one of {valid}")
        return v