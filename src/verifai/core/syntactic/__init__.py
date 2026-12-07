"""Syntactic layer (Phase 2): Stanza annotation cache + dependency-based feature groups.

Phase 2 outcome: syntactic recipes and features gave no significant gain, so they are NOT in the
frozen pipeline. They stay available as optional feature groups, and the cached lemmas/POS tags
feed the semantic layer (WordNet).
"""
from .cache import load_annotation_cache, load_title_cache
from .features import (
    FEATURE_GROUPS, SYNTACTIC_GROUPS, dir_dep_features, direction_of, ent_features,
    is_negation_word, neg_dep_features, svo_features,
)

__all__ = ["load_annotation_cache", "load_title_cache", "neg_dep_features", "svo_features",
           "ent_features", "dir_dep_features", "is_negation_word", "direction_of",
           "FEATURE_GROUPS", "SYNTACTIC_GROUPS"]