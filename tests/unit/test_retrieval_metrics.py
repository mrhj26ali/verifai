"""Golden tests for retrieval metrics."""

from __future__ import annotations

import numpy as np
import pytest

from verifai.application.evaluation.metrics import (
    bootstrap_ci,
    compute_ranks_from_scores,
    compute_retrieval_metrics,
    mean_reciprocal_rank,
    median_rank,
    precision_at_k,
    recall_at_k,
)


class TestRecallAtK:
    """Tests for Recall@k."""
    
    def test_perfect_recall(self) -> None:
        """Test Recall@k with perfect ranking."""
        ranks = np.array([1, 1, 1, 1])
        assert recall_at_k(ranks, k=1) == 1.0
        assert recall_at_k(ranks, k=3) == 1.0
    
    def test_zero_recall(self) -> None:
        """Test Recall@k with no relevant items in top-k."""
        ranks = np.array([10, 20, 30, 40])
        assert recall_at_k(ranks, k=1) == 0.0
        assert recall_at_k(ranks, k=5) == 0.0
    
    def test_partial_recall(self) -> None:
        """Test Recall@k with some relevant items in top-k."""
        ranks = np.array([1, 5, 10, 20])
        assert recall_at_k(ranks, k=1) == 0.25  # 1 out of 4
        assert recall_at_k(ranks, k=5) == 0.5   # 2 out of 4
        assert recall_at_k(ranks, k=10) == 0.75 # 3 out of 4


class TestPrecisionAtK:
    """Tests for Precision@k."""
    
    def test_perfect_precision(self) -> None:
        """Test Precision@k with perfect ranking."""
        ranks = np.array([1, 1, 1])
        assert precision_at_k(ranks, k=1) == 1.0
    
    def test_zero_precision(self) -> None:
        """Test Precision@k with no relevant items."""
        ranks = np.array([10, 20, 30])
        assert precision_at_k(ranks, k=1) == 0.0


class TestMeanReciprocalRank:
    """Tests for MRR."""
    
    def test_perfect_mrr(self) -> None:
        """Test MRR with perfect ranking."""
        ranks = np.array([1, 1, 1])
        assert mean_reciprocal_rank(ranks) == 1.0
    
    def test_mrr_calculation(self) -> None:
        """Test MRR calculation."""
        ranks = np.array([1, 2, 4])
        expected = (1/1 + 1/2 + 1/4) / 3
        assert abs(mean_reciprocal_rank(ranks) - expected) < 1e-6


class TestMedianRank:
    """Tests for median rank."""
    
    def test_median_rank_odd(self) -> None:
        """Test median rank with odd number of queries."""
        ranks = np.array([1, 3, 5])
        assert median_rank(ranks) == 3.0
    
    def test_median_rank_even(self) -> None:
        """Test median rank with even number of queries."""
        ranks = np.array([1, 2, 4, 8])
        assert median_rank(ranks) == 3.0


class TestBootstrapCI:
    """Tests for bootstrap confidence intervals."""
    
    def test_bootstrap_ci_returns_tuple(self) -> None:
        """Test that bootstrap_ci returns a tuple."""
        values = np.array([1, 2, 3, 4, 5])
        ci = bootstrap_ci(values, np.mean, n_bootstrap=100)
        assert isinstance(ci, tuple)
        assert len(ci) == 2
        assert ci[0] <= ci[1]
    
    def test_bootstrap_ci_contains_statistic(self) -> None:
        """Test that CI contains the true statistic."""
        values = np.array([1, 2, 3, 4, 5])
        true_mean = np.mean(values)
        ci = bootstrap_ci(values, np.mean, n_bootstrap=1000)
        assert ci[0] <= true_mean <= ci[1]


class TestComputeRanksFromScores:
    """Tests for rank computation from scores."""
    
    def test_single_gold_per_query(self) -> None:
        """Test rank computation with single gold per query."""
        scores = np.array([
            [0.1, 0.9, 0.3],  # Gold at index 1 -> rank 1
            [0.8, 0.2, 0.5],  # Gold at index 0 -> rank 1
        ])
        gold_indices = [1, 0]
        ranks = compute_ranks_from_scores(scores, gold_indices)
        assert np.array_equal(ranks, [1, 1])
    
    def test_multiple_gold_per_query(self) -> None:
        """Test rank computation with multiple gold per query."""
        scores = np.array([
            [0.1, 0.9, 0.8],  # Gold at indices 1,2 -> rank 1
        ])
        gold_indices = [[1, 2]]
        ranks = compute_ranks_from_scores(scores, gold_indices)
        assert ranks[0] == 1
    
    def test_pessimistic_tie_breaking(self) -> None:
        """Test that ties are counted against the system."""
        scores = np.array([
            [0.5, 0.5, 0.3],  # Gold at index 0, tied with index 1
        ])
        gold_indices = [0]
        ranks = compute_ranks_from_scores(scores, gold_indices)
        # Pessimistic: rank should be 2 (tied items count against us)
        assert ranks[0] == 2


class TestComputeRetrievalMetrics:
    """Tests for comprehensive metric computation."""
    
    def test_compute_retrieval_metrics(self) -> None:
        """Test that compute_retrieval_metrics returns all expected metrics."""
        ranks = np.array([1, 2, 5, 10])
        metrics = compute_retrieval_metrics(ranks, k_values=(1, 3, 5))
        
        assert "mrr" in metrics
        assert "median_rank" in metrics
        assert "recall_at_1" in metrics
        assert "recall_at_3" in metrics
        assert "recall_at_5" in metrics
        assert "precision_at_1" in metrics
        assert "precision_at_3" in metrics
        assert "precision_at_5" in metrics