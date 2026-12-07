"""Builds the named scorers and verifier systems from the config and the stage selections."""
from __future__ import annotations

from verifai.pipeline.features import FeatureBuilder
from verifai.pipeline.scorers import (DenseScorer, HybridScorer, LexicalScorer, LSAScorer,
                                      WordNetExpandScorer)
from verifai.pipeline.verifier import SciFactVerifier


def build_scorers(res, lsa_k: int | None = None, pooling: dict | None = None) -> dict:
    """lexical (frozen foundation), bm25_ref (reference), lsa, dense_<model>..., wordnet."""
    cfg = res.cfg
    f, b = cfg["foundation"], cfg["baseline_reference"]
    res.pooling = dict(pooling or {})
    sc = {"lexical": LexicalScorer(res, f["abstract"]["recipe"], f["sentence"]["recipe"],
                                   f["abstract"]["scorer"], f["sentence"]["scorer"]),
          "bm25_ref": LexicalScorer(res, b["abstract"]["recipe"], b["sentence"]["recipe"], "bm25", "bm25",
                                    (b["abstract"]["k1"], b["abstract"]["b"]),
                                    (b["sentence"]["k1"], b["sentence"]["b"]), name="bm25_ref")}
    sc["lsa"] = LSAScorer(res, res.lsa(), lsa_k or cfg["semantic"]["lsa"]["k_grid"][-2])
    for name in res.enabled_models():
        sc[f"dense_{name}"] = DenseScorer(res, res.dense(name), f"dense_{name}")
    tools = res.wordnet()
    if tools is not None:
        sc["wordnet"] = WordNetExpandScorer(res, tools, f["abstract"]["recipe"], f["sentence"]["recipe"],
                                            cfg["wordnet"]["expansion_weight"])
    return sc


def semantic_space_names(scorers: dict) -> list:
    return [n for n in scorers if n == "lsa" or n.startswith("dense_")]


def fusion_scorer(scorers: dict, fusion: dict, rrf_k: int = 60):
    comps = {n: w for n, w in fusion["components"].items() if w > 0}
    if len(comps) == 1:
        return scorers[next(iter(comps))]
    return HybridScorer({n: scorers[n] for n in comps}, comps, fusion.get("method", "zscore"), rrf_k)


def make_verifier(res, scorers: dict, abs_fusion: dict, sent_fusion: dict) -> SciFactVerifier:
    f, rrf_k = res.cfg["foundation"], res.cfg["fusion"]["rrf_k"]
    abs_sc, sent_sc = fusion_scorer(scorers, abs_fusion, rrf_k), fusion_scorer(scorers, sent_fusion, rrf_k)
    spaces = {n: scorers[n] for n in semantic_space_names(scorers)}
    builder = FeatureBuilder(res, sent_sc, scorers["lexical"], spaces, f["n_evidence"], res.wordnet())
    return SciFactVerifier(res, abs_sc, sent_sc, builder, f["n_evidence"], f["sent_target"])