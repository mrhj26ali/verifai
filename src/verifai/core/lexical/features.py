"""Lexical label features (groups `neg_lex`, `dir_lex`), identical to the Phase 2 definitions."""
from __future__ import annotations

from .lexicon import IMPLICIT_STEMS, NEG_WORDS, clip, direction_of
from .preprocessor import nltk_tokenize, porter


def _neg(tokens) -> int:
    return sum(1 for t in tokens if t in NEG_WORDS)


def _implicit(tokens) -> int:
    return sum(1 for t in tokens if porter(t) in IMPLICIT_STEMS)


def _direction_sum(tokens) -> int:
    return sum(direction_of(t) for t in tokens)


def lexical_features(claim_text: str, ev_texts) -> dict:
    ct = [t.lower() for t in nltk_tokenize(claim_text)]
    et = [t.lower() for s in ev_texts for t in nltk_tokenize(s)]
    nc, ne = min(_neg(ct), 3), min(_neg(et), 3)
    dc, de = clip(_direction_sum(ct)), clip(_direction_sum(et))
    return {
        "lx_neg_claim": float(nc), "lx_neg_ev": float(ne),
        "lx_neg_xor": float((nc > 0) != (ne > 0)), "lx_neg_both": float(nc > 0 and ne > 0),
        "lx_imp_claim": float(min(_implicit(ct), 3)), "lx_imp_ev": float(min(_implicit(et), 3)),
        "lx_dir_claim": dc, "lx_dir_ev": de,
        "lx_dir_conflict": float(dc * de < 0), "lx_dir_agree": float(dc * de > 0),
    }