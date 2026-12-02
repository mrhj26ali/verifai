"""Retrieval and verification metrics with bootstrap confidence intervals."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for a statistic.
    
    Args:
        values: Array of values (e.g., ranks, scores)
        statistic: Function to compute the statistic (e.g., np.mean)
        n_bootstrap: Number of bootstrap resamples
        confidence: Confidence level (e.g., 0.95 for 95% CI)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    
    # Bootstrap resampling
    bootstrap_stats = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        bootstrap_stats.append(statistic(sample))
    
    # Compute percentiles
    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_stats, alpha * 100)
    upper = np.percentile(bootstrap_stats, (1 - alpha) * 100)
    
    return float(lower), float(upper)


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """Compute Recall@k: fraction of queries with relevant item in top-k.
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        k: Cutoff position
        
    Returns:
        Recall@k score (0 to 1)
    """
    return float(np.mean(ranks <= k))


def precision_at_k(ranks: np.ndarray, k: int, n_relevant: int = 1) -> float:
    """Compute Precision@k: fraction of top-k items that are relevant.
    
    Assumes each query has exactly n_relevant relevant items (default: 1).
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        k: Cutoff position
        n_relevant: Number of relevant items per query (default: 1)
        
    Returns:
        Precision@k score (0 to 1)
    """
    # A query contributes 1/k to the average if its (single) relevant
    # item lands in the top-k, and 0 otherwise.
    retrieved = (ranks <= k).astype(int)
    return float(np.mean(retrieved) / k)


def mean_reciprocal_rank(ranks: np.ndarray) -> float:
    """Compute Mean Reciprocal Rank (MRR).
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        
    Returns:
        MRR score (0 to 1)
    """
    return float(np.mean(1.0 / ranks))


def median_rank(ranks: np.ndarray) -> float:
    """Compute median rank.
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        
    Returns:
        Median rank
    """
    return float(np.median(ranks))


def compute_retrieval_metrics(
    ranks: np.ndarray,
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute comprehensive retrieval metrics.
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        k_values: List of k values for Recall@k and Precision@k
        
    Returns:
        Dictionary of metric names to values
    """
    metrics = {
        "mrr": mean_reciprocal_rank(ranks),
        "median_rank": median_rank(ranks),
    }
    
    for k in k_values:
        metrics[f"recall_at_{k}"] = recall_at_k(ranks, k)
        metrics[f"precision_at_{k}"] = precision_at_k(ranks, k)
    
    return metrics


def compute_retrieval_metrics_with_ci(
    ranks: np.ndarray,
    k_values: Sequence[int] = (1, 3, 5, 10),
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, tuple[float, tuple[float, float]]]:
    """Compute retrieval metrics with bootstrap confidence intervals.
    
    Args:
        ranks: Array of ranks (1-indexed) for each query
        k_values: List of k values for Recall@k and Precision@k
        n_bootstrap: Number of bootstrap resamples
        confidence: Confidence level
        seed: Random seed
        
    Returns:
        Dictionary of metric names to (value, (lower, upper)) tuples
    """
    metrics_with_ci = {}
    
    # MRR
    mrr_value = mean_reciprocal_rank(ranks)
    mrr_ci = bootstrap_ci(ranks, mean_reciprocal_rank, n_bootstrap, confidence, seed)
    metrics_with_ci["mrr"] = (mrr_value, mrr_ci)
    
    # Median rank
    median_value = median_rank(ranks)
    median_ci = bootstrap_ci(ranks, median_rank, n_bootstrap, confidence, seed)
    metrics_with_ci["median_rank"] = (median_value, median_ci)
    
    # Recall@k and Precision@k
    for k in k_values:
        recall_value = recall_at_k(ranks, k)
        recall_ci = bootstrap_ci(
            ranks, lambda r, k=k: recall_at_k(r, k), n_bootstrap, confidence, seed
        )
        metrics_with_ci[f"recall_at_{k}"] = (recall_value, recall_ci)
        
        precision_value = precision_at_k(ranks, k)
        precision_ci = bootstrap_ci(
            ranks, lambda r, k=k: precision_at_k(r, k), n_bootstrap, confidence, seed
        )
        metrics_with_ci[f"precision_at_{k}"] = (precision_value, precision_ci)
    
    return metrics_with_ci


def compute_ranks_from_scores(
    scores: np.ndarray,
    gold_indices: Sequence[int | Sequence[int]],
) -> np.ndarray:
    """Compute ranks from similarity scores and gold indices.
    
    For each query, finds the rank of the best gold item.
    Ranks are 1-indexed (best item has rank 1).
    Ties are counted against the system (pessimistic ranking).
    
    Args:
        scores: Matrix of shape (n_queries, n_candidates) with similarity scores
        gold_indices: For each query, either a single gold index or a sequence
                     of gold indices (if multiple relevant items)
                     
    Returns:
        Array of ranks (1-indexed) for each query
    """
    ranks = []
    
    for i, gold in enumerate(gold_indices):
        query_scores = scores[i]
        
        # Handle single or multiple gold indices
        if isinstance(gold, int):
            gold_list = [gold]
        else:
            gold_list = list(gold)
        
        # Get the best score among gold items
        best_gold_score = query_scores[gold_list].max()
        
        # Pessimistic rank:
        #   1 (for the gold item itself)
        # + items strictly better than the best gold
        # + non-gold items tied with the best gold
        non_gold_mask = np.ones(len(query_scores), dtype=bool)
        non_gold_mask[gold_list] = False
        
        rank = int(
            (query_scores > best_gold_score).sum()
            + (query_scores[non_gold_mask] >= best_gold_score).sum()
            + 1
        )
        ranks.append(rank)
    
    return np.array(ranks)