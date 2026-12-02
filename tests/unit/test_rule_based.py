"""Tests for RuleBasedVerifier."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from verifai.core.schemas import Claim, Evidence, Label
from verifai.verifiers.rule_based import RuleBasedVerifier, _get_direction, _has_negation


@pytest.fixture
def dummy_model():
    """A dummy trained model for testing."""
    model = make_pipeline(StandardScaler(), LogisticRegression())
    X = np.array([
        [0.1, 0.0, 0.1, 0.1, 0, 0, 0, 0, 0, 0, 0],
        [0.5, 0.0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0],
        [0.9, 0.0, 0.9, 0.9, 0, 0, 0, 0, 0, 0, 0],
    ])
    y = np.array(["CONTRADICT", "NEI", "SUPPORT"])
    model.fit(X, y)
    return model


@pytest.fixture
def verifier(dummy_model):
    return RuleBasedVerifier(model=dummy_model)


def test_verify_with_evidence(verifier: RuleBasedVerifier) -> None:
    """Test verification with evidence."""
    claim = Claim(
        id=1,
        text="Drug X increases survival.",
        cited_doc_ids=(1,),
        label=Label.SUPPORT,
    )
    evidence = [
        Evidence(
            doc_id=1,
            sentence_indices=(0,),
            relevance_score=0.9,
            text="Drug X increases survival rate.",
            metadata={"sim1": 0.9, "sim2": 0.1, "gap": 0.8, "doc_sim": 0.9},
        )
    ]

    verdict = verifier.verify(claim, evidence)

    assert verdict.claim_id == 1
    assert verdict.label in (Label.SUPPORT, Label.NEI, Label.CONTRADICT)
    assert 0.0 <= verdict.confidence <= 1.0
    assert len(verdict.evidence) == 1


def test_verify_without_evidence(verifier: RuleBasedVerifier) -> None:
    """Test verification without evidence returns NEI."""
    claim = Claim(
        id=2,
        text="Test claim",
        cited_doc_ids=(),
        label=Label.NEI,
    )
    verdict = verifier.verify(claim, [])

    assert verdict.label == Label.NEI
    assert verdict.confidence == 1.0


def test_get_direction_up() -> None:
    """Test direction detection for upward wording."""
    assert _get_direction("The treatment increases survival") > 0
    assert _get_direction("The drug promotes growth") > 0


def test_get_direction_down() -> None:
    """Test direction detection for downward wording."""
    assert _get_direction("The treatment decreases survival") < 0
    assert _get_direction("The drug inhibits growth") < 0


def test_get_direction_neutral() -> None:
    """Test direction detection for neutral wording."""
    assert _get_direction("The study examines the data") == 0


def test_has_negation() -> None:
    """Test negation detection."""
    assert _has_negation("The drug does not work") == 1
    assert _has_negation("The drug is not effective") == 1
    assert _has_negation("The drug works well") == 0