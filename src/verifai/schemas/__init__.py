"""VerifAI schemas: Pydantic models for claims, abstracts, and configs."""
from .claim import Claim, Abstract, EvidenceItem
from .config import SciFactConfig, DataPaths

__all__ = ["Claim", "Abstract", "EvidenceItem", "SciFactConfig", "DataPaths"]