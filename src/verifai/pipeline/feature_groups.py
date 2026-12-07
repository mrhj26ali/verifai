"""Feature-group registry: group name -> column names."""
from __future__ import annotations

from verifai.core.syntactic import FEATURE_GROUPS as SYNTACTIC_FEATURES

LEXICAL_GROUPS = {
    "sim": ["sim_top1", "sim_mean", "sim_gap", "abs_score_norm", "overlap_frac"],
    "neg_lex": ["lx_neg_claim", "lx_neg_ev", "lx_neg_xor", "lx_neg_both", "lx_imp_claim", "lx_imp_ev"],
    "dir_lex": ["lx_dir_claim", "lx_dir_ev", "lx_dir_conflict", "lx_dir_agree"],
}
WORDNET_COLUMNS = ["wn_antonym_hits", "wn_antonym_any", "wn_syn_overlap", "wn_cov"]
GATE_COLUMNS = ["gate_abs_z", "gate_abs_margin", "gate_rank_log"]


def semantic_columns(space: str, dense: bool) -> list:
    cols = [f"{space}_top1", f"{space}_mean", f"{space}_gap", f"{space}_doc", f"{space}_doc_margin"]
    return cols + ([f"{space}_cov"] if dense else [])


def build_registry(spaces, dense_spaces, wordnet: bool, syntactic: bool) -> dict:
    reg = dict(LEXICAL_GROUPS)
    if syntactic:
        reg.update(SYNTACTIC_FEATURES)
    for s in spaces:
        reg[f"sem_{s}"] = semantic_columns(s, s in dense_spaces)
    if wordnet:
        reg["wordnet"] = WORDNET_COLUMNS
    reg["gate"] = GATE_COLUMNS
    return reg


def columns_for(groups, registry: dict) -> list:
    missing = [g for g in groups if g not in registry]
    if missing:
        raise KeyError(f"Unknown feature groups {missing}. Known: {list(registry)}")
    return [c for g in groups for c in registry[g]]