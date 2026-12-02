"""Tests for core domain models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from verifai.core.schemas import Abstract, Claim, Evidence, Label, Verdict


class TestLabel:
    """Tests for Label enum."""
    
    def test_from_string_canonical(self) -> None:
        """Test mapping canonical label strings."""
        assert Label.from_string("SUPPORT") == Label.SUPPORT
        assert Label.from_string("CONTRADICT") == Label.CONTRADICT
        assert Label.from_string("NEI") == Label.NEI
    
    def test_from_string_variant(self) -> None:
        """Test mapping dataset variant 'NO INFO'."""
        assert Label.from_string("NO INFO") == Label.NEI
    
    def test_from_string_case_insensitive(self) -> None:
        """Test case-insensitive mapping."""
        assert Label.from_string("support") == Label.SUPPORT
        assert Label.from_string("Contradict") == Label.CONTRADICT
    
    def test_from_string_invalid(self) -> None:
        """Test invalid label raises error."""
        from verifai.core.errors import LabelMappingError
        with pytest.raises(LabelMappingError):
            Label.from_string("INVALID")


class TestEvidence:
    """Tests for Evidence model."""
    
    def test_creation(self) -> None:
        """Test basic evidence creation."""
        evidence = Evidence(doc_id=1, sentence_indices=(0, 1, 2))
        assert evidence.doc_id == 1
        assert evidence.sentence_indices == (0, 1, 2)
        assert evidence.relevance_score == 0.0
    
    def test_immutability(self) -> None:
        """Test evidence is immutable."""
        evidence = Evidence(doc_id=1, sentence_indices=(0,))
        with pytest.raises(ValidationError):
            evidence.doc_id = 2  # type: ignore
    
    def test_sentence_indices_sorted(self) -> None:
        """Test sentence indices are sorted."""
        evidence = Evidence(doc_id=1, sentence_indices=(5, 2, 0))
        assert evidence.sentence_indices == (0, 2, 5)
    
    def test_sentence_indices_deduplicated(self) -> None:
        """Test duplicate sentence indices are removed."""
        evidence = Evidence(doc_id=1, sentence_indices=(0, 1, 1, 2))
        assert evidence.sentence_indices == (0, 1, 2)
    
    def test_empty_sentence_indices_valid(self) -> None:
        """Test empty sentence indices are valid (abstract-level retrieval)."""
        evidence = Evidence(doc_id=1, sentence_indices=())
        assert evidence.sentence_indices == ()
    
    def test_negative_sentence_indices_invalid(self) -> None:
        """Test negative sentence indices raise error."""
        with pytest.raises(ValidationError):
            Evidence(doc_id=1, sentence_indices=(-1,))


class TestClaim:
    """Tests for Claim model."""
    
    def test_creation(self, sample_claim: Claim) -> None:
        """Test basic claim creation."""
        assert sample_claim.id == 1
        assert sample_claim.label == Label.SUPPORT
        assert len(sample_claim.evidence) == 1
    
    def test_immutability(self, sample_claim: Claim) -> None:
        """Test claim is immutable."""
        with pytest.raises(ValidationError):
            sample_claim.id = 2  # type: ignore
    
    def test_empty_text_invalid(self) -> None:
        """Test empty claim text raises error."""
        with pytest.raises(ValidationError):
            Claim(
                id=1,
                text="",
                cited_doc_ids=(1,),
                label=Label.SUPPORT,
            )
    
    def test_whitespace_text_invalid(self) -> None:
        """Test whitespace-only claim text raises error."""
        with pytest.raises(ValidationError):
            Claim(
                id=1,
                text="   ",
                cited_doc_ids=(1,),
                label=Label.SUPPORT,
            )


class TestAbstract:
    """Tests for Abstract model."""
    
    def test_creation(self, sample_abstract: Abstract) -> None:
        """Test basic abstract creation."""
        assert sample_abstract.doc_id == 123
        assert len(sample_abstract.sentences) == 3
    
    def test_empty_sentences_invalid(self) -> None:
        """Test empty sentences raise error."""
        with pytest.raises(ValidationError):
            Abstract(doc_id=1, title="Test", sentences=())


class TestVerdict:
    """Tests for Verdict model."""
    
    def test_creation(self) -> None:
        """Test basic verdict creation."""
        verdict = Verdict(
            claim_id=1,
            label=Label.SUPPORT,
            confidence=0.95,
        )
        assert verdict.claim_id == 1
        assert verdict.confidence == 0.95
    
    def test_confidence_bounds(self) -> None:
        """Test confidence must be in [0, 1]."""
        with pytest.raises(ValidationError):
            Verdict(claim_id=1, label=Label.SUPPORT, confidence=1.5)
        
        with pytest.raises(ValidationError):
            Verdict(claim_id=1, label=Label.SUPPORT, confidence=-0.1)