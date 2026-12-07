"""Score fusion (z-score or reciprocal rank) and CV-tuned weights.

Both methods are linear in a per-component transform, so a weight grid is cheap to evaluate.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.model_selection import KFold

from verifai.evaluation.ranks import rank_of


def zscore_rows(M) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    mu, sd = M.mean(axis=1, keepdims=True), M.std(axis=1, keepdims=True)
    ok = sd > 1e-12
    return np.where(ok, (M - mu) / np.where(ok, sd, 1.0), 0.0)


def rrf_rows(M, k: int = 60) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    ranks = np.argsort(np.argsort(-M, axis=1, kind="stable"), axis=1) + 1
    return 1.0 / (k + ranks)


def transform_rows(M, method: str, rrf_k: int = 60) -> np.ndarray:
    if method == "zscore":
        return zscore_rows(M)
    if method == "rrf":
        return rrf_rows(M, rrf_k)
    raise ValueError(f"Unknown fusion method '{method}'")


def fuse_matrices(mats, weights, method: str = "zscore", rrf_k: int = 60) -> np.ndarray:
    return sum(float(w) * transform_rows(m, method, rrf_k) for m, w in zip(mats, weights))


def simplex_grid(n: int, step: float = 0.1) -> list:
    m = int(round(1.0 / step))
    grid = [tuple(i / m for i in combo) for combo in itertools.product(range(m + 1), repeat=n) if sum(combo) == m]
    return sorted(grid, key=lambda w: tuple(-x for x in w))      # ties favour the first (lexical) anchor


def prepare_items(raw, method: str, rrf_k: int = 60) -> list:
    """raw: [(list_of_component_score_vectors, gold_indices)] -> [(transformed C x N, gold)]."""
    return [(transform_rows(np.stack(vs), method, rrf_k), np.asarray(g, dtype=int)) for vs, g in raw]


def _pessimistic_rank(f: np.ndarray, gold: np.ndarray) -> int:
    return int((f >= f[gold].max()).sum())


def mean_reciprocal_rank(items, w) -> float:
    return float(np.mean([1.0 / _pessimistic_rank(w @ T, g) for T, g in items]))


def tune_weights(items, n_components: int, step: float = 0.1):
    best_w, best_m = None, -1.0
    for w in simplex_grid(n_components, step):
        m = mean_reciprocal_rank(items, np.asarray(w))
        if m > best_m + 1e-12:
            best_w, best_m = np.asarray(w), m
    return best_w, best_m


def cv_fused_ranks(raw, method: str, step: float = 0.1, rrf_k: int = 60, n_splits: int = 5, seed: int = 42):
    """Held-out ranks of the fused scorer (weights tuned on the other folds) + weights tuned on all items."""
    items = prepare_items(raw, method, rrf_k)
    n, n_comp = len(items), items[0][0].shape[0]
    ranks = np.zeros(n, dtype=int)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(n)):
        w, _ = tune_weights([items[i] for i in tr], n_comp, step)
        for i in te:
            T, g = items[i]
            ranks[i] = rank_of(w @ T, g)
    w_all, _ = tune_weights(items, n_comp, step)
    return ranks, w_all