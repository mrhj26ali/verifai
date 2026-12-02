"""Orchestration pipeline for claim verification."""

from __future__ import annotations

from verifai.core.protocols import RetrieverPort, VerifierPort
from verifai.core.schemas import Claim, Verdict

class VerificationPipeline:
    """Wires retriever and verifier together via dependency injection."""
    
    def __init__(self, retriever: RetrieverPort, verifier: VerifierPort):
        self.retriever = retriever
        self.verifier = verifier

    def process(self, claim: Claim, top_k: int = 3) -> Verdict:
        """Retrieve evidence and verify the claim."""
        evidence = self.retriever.retrieve(claim, top_k=top_k)
        return self.verifier.verify(claim, evidence)