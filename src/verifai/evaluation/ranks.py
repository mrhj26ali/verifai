from __future__ import annotations

import numpy as np


def rank_of(scores, cols) -> int:
    """1-based rank of the best-placed column in `cols` (stable ties: all-zero scores cannot look good)."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order))
    return int(pos[list(cols)].min()) + 1


def summarize_ranks(ranks, ks=(1, 3, 10)) -> dict:
    r = np.asarray(list(ranks.values()) if isinstance(ranks, dict) else ranks, dtype=float)
    out = {"n": int(len(r))}
    for k in ks:
        out[f"Top-{k}"] = float((r <= k).mean()) if len(r) else float("nan")
    out["MRR"] = float((1.0 / r).mean()) if len(r) else float("nan")
    return out


def abstract_ranks(S, claims, doc_pos) -> dict:
    """claim_id -> rank of the best gold abstract (claims with evidence only). Rows of S follow `claims`."""
    ranks = {}
    for i, c in enumerate(claims):
        cols = [doc_pos[d] for d in c["gold_docs"] if d in doc_pos]
        if cols:
            ranks[c["id"]] = rank_of(S[i], cols)
    return ranks


def gold_sentence_columns(gold, n_sents: int, target: str = "any") -> list:
    g = [i for i in gold if i < n_sents]
    if not g:
        return []
    return [min(g)] if target == "first" else g


def sentence_ranks(scorer, claims, target: str = "any") -> dict:
    """(claim_id, doc_id) -> rank of the best gold sentence inside the true abstract (oracle abstract)."""
    ranks = {}
    for c in claims:
        for doc_id, gold in c["evidence"].items():
            sc = scorer.sentence_scores(c, doc_id)
            cols = gold_sentence_columns(gold, len(sc), target)
            if cols:
                ranks[(c["id"], doc_id)] = rank_of(sc, cols)
    return ranks