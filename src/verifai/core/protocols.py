"""Port definitions for VerifAI adapters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from verifai.core.schemas import Claim, Evidence, Verdict


class RetrieverPort(Protocol):
    """Port for evidence retrieval adapters.
    
    Retrieves relevant evidence for a given claim.
    """
    
    def retrieve(self, claim: Claim, top_k: int) -> list[Evidence]:
        """Retrieve top-k evidence for a claim.
        
        Args:
            claim: The claim to retrieve evidence for
            top_k: Maximum number of evidence pieces to return
            
        Returns:
            List of Evidence objects ranked by relevance (descending)
        """
        ...


class VerifierPort(Protocol):
    """Port for claim verification adapters.
    
    Verifies a claim against provided evidence.
    """
    
    def verify(self, claim: Claim, evidence: Sequence[Evidence]) -> Verdict:
        """Verify a claim against evidence.
        
        Args:
            claim: The claim to verify
            evidence: Evidence to use for verification
            
        Returns:
            Verdict with predicted label and confidence
        """
        ...