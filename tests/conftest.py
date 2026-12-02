"""Test fixtures for VerifAI."""

from __future__ import annotations

import pytest

from verifai.core.schemas import Abstract, Claim, Evidence, Label


@pytest.fixture
def sample_evidence() -> Evidence:
    """Sample evidence for testing."""
    return Evidence(
        doc_id=123,
        sentence_indices=(0, 2, 5),
        relevance_score=0.85,
    )


@pytest.fixture
def sample_claim(sample_evidence: Evidence) -> Claim:
    """Sample claim for testing."""
    return Claim(
        id=1,
        text="Test claim about scientific findings.",
        cited_doc_ids=(123, 456),
        label=Label.SUPPORT,
        evidence=(sample_evidence,),
    )


@pytest.fixture
def sample_abstract() -> Abstract:
    """Sample abstract for testing."""
    return Abstract(
        doc_id=123,
        title="Test Abstract Title",
        sentences=(
            "First sentence of the abstract.",
            "Second sentence with important information.",
            "Third sentence.",
        ),
    )