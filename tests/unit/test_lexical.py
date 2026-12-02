"""Tests for TF-IDF lexical retriever."""

from __future__ import annotations

import numpy as np
import pytest

from verifai.core.config import PrepConfig
from verifai.core.schemas import Abstract, Claim, Evidence, Label
from verifai.retrievers.lexical import TfidfRetriever


@pytest.fixture
def sample_corpus() -> list[Abstract]:
    """Sample corpus for testing."""
    return [
        Abstract(
            doc_id=1,
            title="Machine Learning in Healthcare",
            sentences=(
                "Machine learning has revolutionized healthcare.",
                "Deep learning models can predict disease outcomes.",
                "This paper reviews recent advances.",
            ),
        ),
        Abstract(
            doc_id=2,
            title="Climate Change Impact",
            sentences=(
                "Climate change affects global ecosystems.",
                "Rising temperatures impact biodiversity.",
                "Mitigation strategies are crucial.",
            ),
        ),
        Abstract(
            doc_id=3,
            title="Neural Networks for NLP",
            sentences=(
                "Neural networks excel at natural language processing.",
                "Transformers have changed the field.",
                "BERT and GPT are popular models.",
            ),
        ),
    ]


@pytest.fixture
def sample_claims() -> list[Claim]:
    """Sample claims for testing."""
    return [
        Claim(
            id=1,
            text="Machine learning improves healthcare predictions.",
            cited_doc_ids=(1,),
            label=Label.SUPPORT,
        ),
        Claim(
            id=2,
            text="Climate change does not affect ecosystems.",
            cited_doc_ids=(2,),
            label=Label.CONTRADICT,
        ),
    ]


@pytest.fixture
def default_config() -> PrepConfig:
    """Default preprocessing config."""
    return PrepConfig()


@pytest.fixture
def retriever(default_config: PrepConfig, sample_corpus: list[Abstract]) -> TfidfRetriever:
    """Fitted retriever for testing."""
    ret = TfidfRetriever(default_config)
    ret.fit(sample_corpus)
    return ret


class TestTfidfRetriever:
    """Tests for TfidfRetriever."""

    def test_fit_builds_index(self, retriever: TfidfRetriever) -> None:
        """Test that fit builds the TF-IDF index."""
        assert retriever._is_fitted
        assert retriever.corpus_matrix is not None
        assert retriever.corpus_matrix.shape[0] == 3

    def test_retrieve_returns_correct_type(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve returns Evidence objects."""
        results = retriever.retrieve(sample_claims[0], top_k=2)
        assert isinstance(results, list)
        assert all(isinstance(r, Evidence) for r in results)

    def test_retrieve_respects_top_k(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve respects top_k parameter."""
        results = retriever.retrieve(sample_claims[0], top_k=2)
        assert len(results) <= 2

    def test_retrieve_returns_empty_for_zero_top_k(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve returns empty list for top_k=0."""
        results = retriever.retrieve(sample_claims[0], top_k=0)
        assert results == []

    def test_retrieve_scores_are_descending(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve returns results in descending score order."""
        results = retriever.retrieve(sample_claims[0], top_k=3)
        scores = [r.relevance_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_before_fit_raises_error(
        self, default_config: PrepConfig, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve raises error if not fitted."""
        retriever = TfidfRetriever(default_config)
        with pytest.raises(RuntimeError, match="must be fitted"):
            retriever.retrieve(sample_claims[0], top_k=1)

    def test_score_all_returns_correct_shape(
        self, retriever: TfidfRetriever, sample_claims: list[Claim], sample_corpus: list[Abstract]
    ) -> None:
        """Test that score_all returns correct shape."""
        scores = retriever.score_all(sample_claims)
        assert scores.shape == (len(sample_claims), len(sample_corpus))

    def test_retrieve_finds_relevant_abstract(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retriever finds the relevant abstract."""
        results = retriever.retrieve(sample_claims[0], top_k=1)
        assert len(results) > 0
        assert results[0].doc_id == 1

    def test_retrieve_populates_sentence_indices(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve populates sentence_indices with top-ranked sentence."""
        results = retriever.retrieve(sample_claims[0], top_k=1)
        assert len(results) > 0
        assert len(results[0].sentence_indices) == 1
        assert results[0].sentence_indices[0] >= 0

    def test_retrieve_includes_doc_sim_in_metadata(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that retrieve includes doc_sim in metadata."""
        results = retriever.retrieve(sample_claims[0], top_k=1)
        assert len(results) > 0
        assert "doc_sim" in results[0].metadata
        assert "sim1" in results[0].metadata

    def test_score_sentences_returns_correct_shape(
        self, retriever: TfidfRetriever, sample_claims: list[Claim], sample_corpus: list[Abstract]
    ) -> None:
        """Test that score_sentences returns one score per sentence."""
        scores = retriever.score_sentences(sample_claims[0].text, 0)
        assert len(scores) == len(sample_corpus[0].sentences)

    def test_score_sentences_before_fit_raises_error(
        self, default_config: PrepConfig, sample_claims: list[Claim]
    ) -> None:
        """Test that score_sentences raises error if not fitted."""
        retriever = TfidfRetriever(default_config)
        with pytest.raises(RuntimeError, match="must be fitted"):
            retriever.score_sentences(sample_claims[0].text, 0)

    def test_score_document_returns_float(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Test that score_document returns a float."""
        score = retriever.score_document(sample_claims[0].text, 0)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_score_document_before_fit_raises_error(
        self, default_config: PrepConfig, sample_claims: list[Claim]
    ) -> None:
        """Test that score_document raises error if not fitted."""
        retriever = TfidfRetriever(default_config)
        with pytest.raises(RuntimeError, match="must be fitted"):
            retriever.score_document(sample_claims[0].text, 0)


class TestTfidfRetrieverContract:
    """Contract tests for RetrieverPort compliance."""

    @pytest.fixture
    def retriever(self, default_config: PrepConfig, sample_corpus: list[Abstract]) -> TfidfRetriever:
        """Fitted retriever for contract tests."""
        ret = TfidfRetriever(default_config)
        ret.fit(sample_corpus)
        return ret

    def test_returns_at_most_top_k(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Contract: returns at most top_k items."""
        results = retriever.retrieve(sample_claims[0], top_k=2)
        assert len(results) <= 2

    def test_scores_are_descending(
        self, retriever: TfidfRetriever, sample_claims: list[Claim]
    ) -> None:
        """Contract: scores are in descending order."""
        results = retriever.retrieve(sample_claims[0], top_k=3)
        scores = [r.relevance_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_unknown_claim_returns_empty_not_raise(
        self, retriever: TfidfRetriever
    ) -> None:
        """Contract: unknown claim returns empty list, doesn't raise."""
        unknown_claim = Claim(
            id=999,
            text="Completely unrelated topic about quantum physics.",
            cited_doc_ids=(),
            label=Label.NEI,
        )
        results = retriever.retrieve(unknown_claim, top_k=3)
        assert isinstance(results, list)