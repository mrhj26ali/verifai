"""Semantic similarity features for the labeler.

Compatible with the existing [sim, neg_lex, dir_lex] feature set.
"""
import numpy as np
from typing import List


def semantic_similarity_features(
    query_embedding: np.ndarray,
    evidence_embeddings: List[np.ndarray],
) -> dict:
    """Compute semantic similarity features between query and evidence.
    
    Returns:
        dict with keys: sem_top1, sem_mean, sem_gap
    """
    if not evidence_embeddings:
        return {"sem_top1": 0.0, "sem_mean": 0.0, "sem_gap": 0.0}
    
    # Compute cosine similarities
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(query_embedding.reshape(1, -1), evidence_embeddings).ravel()
    
    # Sort descending
    sims_sorted = np.sort(sims)[::-1]
    
    return {
        "sem_top1": float(sims_sorted[0]) if len(sims_sorted) > 0 else 0.0,
        "sem_mean": float(np.mean(sims_sorted[:2])) if len(sims_sorted) >= 2 else float(sims_sorted[0]) if len(sims_sorted) > 0 else 0.0,
        "sem_gap": float(sims_sorted[0] - sims_sorted[1]) if len(sims_sorted) > 1 else float(sims_sorted[0]) if len(sims_sorted) > 0 else 0.0,
    }