"""Domain exceptions for VerifAI."""

from __future__ import annotations


class VerifAIError(Exception):
    """Base exception for all VerifAI domain errors."""


class DatasetNotFoundError(VerifAIError):
    """Raised when a required dataset file is missing."""


class LabelMappingError(VerifAIError):
    """Raised when a label cannot be mapped to the domain enum."""


class DuplicateClaimError(VerifAIError):
    """Raised when duplicate claims are detected across splits."""