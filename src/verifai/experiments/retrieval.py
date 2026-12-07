"""Stage 1 (abstracts) and stage 2 (sentences): component comparison and CV-tuned fusion on TRAIN."""
from __future__ import annotations

import pandas as pd

from verifai.core.semantic.fusion import cv_fused_ranks
from verifai.evaluation.compare import select_best
from verifai.evaluation.ranks import abstract_ranks, gold_sentence_columns, sentence_ranks, summarize_ranks
from verifai.pipeline.scorers import DenseScorer, LSAScorer


def _ev(claims) -> list:
    return [c for c in claims if c["has_evidence"]]


def pooling_scan(res, claims, schemes=("mean", "idf", "sif")):
    ev, rows, best = _ev(claims), [], {}
    for name in res.enabled_models():
        mrr = {}
        for scheme in schemes:
            sc = DenseScorer(res, res.dense(name, scheme), f"dense_{name}")
            m = summarize_ranks(abstract_ranks(sc.abstract_scores(ev), ev, res.doc_pos))
            rows.append({"model": name, "pooling": scheme, **m})
            mrr[scheme] = m["MRR"]
        best[name] = max(mrr, key=mrr.get)
    return pd.DataFrame(rows).set_index(["model", "pooling"]), best


def lsa_k_scan(res, claims, ks=None):
    ev, rows, space = _ev(claims), [], res.lsa()
    for k in ks or res.cfg["semantic"]["lsa"]["k_grid"]:
        sc = LSAScorer(res, space, k)
        rows.append({"k": min(k, space.max_k), **summarize_ranks(abstract_ranks(sc.abstract_scores(ev), ev, res.doc_pos))})
    table = pd.DataFrame(rows).set_index("k")
    return table, int(table["MRR"].idxmax())


def component_names(scorers) -> list:
    return [n for n in scorers if n != "bm25_ref"]


def default_combos(scorers) -> list:
    """Anchor 'lexical' + one semantic component; plus lexical+LSA+each dense model."""
    others = [n for n in component_names(scorers) if n != "lexical"]
    combos = [("lexical", n) for n in others]
    combos += [("lexical", "lsa", n) for n in others if n.startswith("dense_")]
    return combos


# ---- stage 1: abstracts ---------------------------------------------------------------------
def abstract_component_ranks(res, scorers, claims) -> dict:
    ev = _ev(claims)
    return {n: abstract_ranks(s.abstract_scores(ev), ev, res.doc_pos) for n, s in scorers.items()}


def abstract_fusion_search(res, scorers, claims, combos=None):
    cfg = res.cfg["fusion"]
    ev = _ev(claims)
    gold = [[res.doc_pos[d] for d in c["gold_docs"] if d in res.doc_pos] for c in ev]
    ranks_out, weights_out = {}, {}
    for combo in combos or default_combos(scorers):
        mats = [scorers[n].abstract_scores(ev) for n in combo]
        raw = [([m[i] for m in mats], gold[i]) for i in range(len(ev))]
        for method in cfg["methods"]:
            ranks, w = cv_fused_ranks(raw, method, cfg["weight_step"], cfg["rrf_k"],
                                      res.cfg["evaluation"]["cv_folds"], res.cfg["seed"])
            key = f"{'+'.join(combo)} [{method}]"
            ranks_out[key] = {c["id"]: int(r) for c, r in zip(ev, ranks)}
            weights_out[key] = {"components": dict(zip(combo, map(float, w))), "method": method}
    return ranks_out, weights_out


# ---- stage 2: sentences ---------------------------------------------------------------------
def sentence_component_ranks(res, scorers, claims) -> dict:
    ev, target = _ev(claims), res.cfg["foundation"]["sent_target"]
    return {n: sentence_ranks(s, ev, target) for n, s in scorers.items()}


def sentence_fusion_search(res, scorers, claims, combos=None):
    cfg, target = res.cfg["fusion"], res.cfg["foundation"]["sent_target"]
    ev = _ev(claims)
    combos = combos or default_combos(scorers)
    pairs = []
    for c in ev:
        for doc_id, gold in c["evidence"].items():
            n = len(scorers["lexical"].sentence_scores(c, doc_id))
            cols = gold_sentence_columns(gold, n, target)
            if cols:
                pairs.append(((c["id"], doc_id), cols))
    ranks_out, weights_out = {}, {}
    claim_by_id = {c["id"]: c for c in ev}
    for combo in combos:
        raw = [([scorers[n].sentence_scores(claim_by_id[k[0]], k[1]) for n in combo], cols) for k, cols in pairs]
        for method in cfg["methods"]:
            ranks, w = cv_fused_ranks(raw, method, cfg["weight_step"], cfg["rrf_k"],
                                      res.cfg["evaluation"]["cv_folds"], res.cfg["seed"])
            key = f"{'+'.join(combo)} [{method}]"
            ranks_out[key] = {k: int(r) for (k, _), r in zip(pairs, ranks)}
            weights_out[key] = {"components": dict(zip(combo, map(float, w))), "method": method}
    return ranks_out, weights_out


def pick_fusion(table, weights: dict, baseline: str = "lexical") -> dict:
    best = select_best(table, baseline)
    if best == baseline:
        return {"components": {baseline: 1.0}, "method": "zscore", "name": baseline}
    return {**weights[best], "name": best}