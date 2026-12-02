"""Tests for VerificationPipeline."""

import pytest
from unittest.mock import MagicMock

from verifai.application.pipeline import VerificationPipeline
from verifai.core.schemas import Claim, Evidence, Label, Verdict

@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        Evidence(doc_id=1, sentence_indices=(0,), relevance_score=0.8, text="Mock evidence")
    ]
    return retriever

@pytest.fixture
def mock_verifier():
    verifier = MagicMock()
    verifier.verify.return_value = Verdict(claim_id=1, label=Label.SUPPORT, confidence=0.9)
    return verifier

@pytest.fixture
def pipeline(mock_retriever, mock_verifier):
    return VerificationPipeline(retriever=mock_retriever, verifier=mock_verifier)

def test_pipeline_process(pipeline):
    claim = Claim(id=1, text="Test claim", cited_doc_ids=(1,), label=Label.SUPPORT)
    
    verdict = pipeline.process(claim, top_k=3)
    
    assert verdict.label == Label.SUPPORT
    assert verdict.confidence == 0.9
    
    # Verify DI worked: retriever was called with correct args
    pipeline.retriever.retrieve.assert_called_once_with(claim, top_k=3)
    
    # Verify DI worked: verifier was called with the retrieved evidence
    pipeline.verifier.verify.assert_called_once()
    call_args = pipeline.verifier.verify.call_args
    assert call_args[0][0] == claim
    assert len(call_args[0][1]) == 1
    assert call_args[0][1][0].doc_id == 1