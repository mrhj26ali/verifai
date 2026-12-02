"""Core domain models, ports, and configuration."""

from verifai.core.config import PrepConfig
from verifai.core.errors import (
    DatasetNotFoundError,
    DuplicateClaimError,
    LabelMappingError,
    VerifAIError,
)
from verifai.core.protocols import RetrieverPort, VerifierPort
from verifai.core.schemas import Abstract, Claim, Evidence, Label, Verdict

__all__ = [
    # Models
    "Abstract",
    "Claim",
    "Evidence",
    "Label",
    "Verdict",
    # Config
    "PrepConfig",
    # Ports
    "RetrieverPort",
    "VerifierPort",
    # Errors
    "VerifAIError",
    "DatasetNotFoundError",
    "LabelMappingError",
    "DuplicateClaimError",
]