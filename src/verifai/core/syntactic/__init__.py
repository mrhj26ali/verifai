"""Syntactic module: Stanza-based features for claim verification.

Phase 2 findings (frozen):
- Syntactic retrieval recipes (syn_lemma*) did NOT improve over lexical baseline.
- Syntactic labeling features (neg_dep, svo, ent, dir_dep) did NOT improve Macro-F1.
- BM25 wins retrieval but loses end-to-end due to calibration.

This module keeps the reusable parts:
- Stanza cache loader (the cache exists at 100% coverage)
- Syntactic feature extractors (for potential Phase 3 experiments)
- Negation/direction helpers (useful for NO INFO calibration)
"""
from .cache import load_annotation_cache, load_title_cache
from .features import (
    neg_dep_features,
    svo_features,
    ent_features,
    dir_dep_features,
    is_negation_word,
    direction_of,
    FEATURE_GROUPS,
    SYNTACTIC_GROUPS,
)

__all__ = [
    "load_annotation_cache",
    "load_title_cache",
    "neg_dep_features",
    "svo_features",
    "ent_features",
    "dir_dep_features",
    "is_negation_word",
    "direction_of",
    "FEATURE_GROUPS",
    "SYNTACTIC_GROUPS",
]