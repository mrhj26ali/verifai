"""Pre-registered hypothesis checks (H1-H4) on the frozen configuration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from verifai.core.semantic.coverage import has_gene
from verifai.core.semantic.text_units import surface_tokens
from verifai.evaluation.compare import compare_ranks, paired_bootstrap
from verifai.evaluation.ranks import abstract_ranks, sentence_ranks
from verifai.pipeline.factory import fusion_scorer


def h1_abstract(res, scorers, frozen, claims) -> pd.DataFrame:
    ev, ecfg = [c for c in claims if c["has_evidence"]], res.cfg["evaluation"]
    fused = fusion_scorer(scorers, frozen["abstract_fusion"], res.cfg["fusion"]["rrf_k"])
    systems = {"lexical (frozen)": scorers["lexical"], "selected fusion": fused, "BM25 (reference)": scorers["bm25_ref"]}
    ranks = {n: abstract_ranks(s.abstract_scores(ev), ev, res.doc_pos) for n, s in systems.items()}
    return compare_ranks(ranks, "lexical (frozen)", tuple(ecfg["ks_abstract"]), ecfg["n_boot"], res.cfg["seed"])


def h2_sentence(res, scorers, frozen, claims) -> pd.DataFrame:
    ev, ecfg = [c for c in claims if c["has_evidence"]], res.cfg["evaluation"]
    fused = fusion_scorer(scorers, frozen["sentence_fusion"], res.cfg["fusion"]["rrf_k"])
    target = res.cfg["foundation"]["sent_target"]
    systems = {"lexical (frozen)": scorers["lexical"], "selected fusion": fused, "BM25 (reference)": scorers["bm25_ref"]}
    ranks = {n: sentence_ranks(s, ev, target) for n, s in systems.items()}
    return compare_ranks(ranks, "lexical (frozen)", tuple(ecfg["ks_sentence"]), ecfg["n_boot"], res.cfg["seed"])


def h4_gene_heavy(res, scorers, claims) -> pd.DataFrame:
    """MRR of each dense model on claims with gene-like tokens vs the rest; domain-vs-GloVe paired difference."""
    ev = [c for c in claims if c["has_evidence"]]
    gene = np.array([has_gene(surface_tokens(c["claim"])) for c in ev])
    dense = {n: s for n, s in scorers.items() if n.startswith("dense_")}
    rr = {}
    for n, s in dense.items():
        r = abstract_ranks(s.abstract_scores(ev), ev, res.doc_pos)
        rr[n] = np.array([1.0 / r[c["id"]] for c in ev])
    rows = [{"model": n, "gene-heavy n": int(gene.sum()), "MRR gene-heavy": float(v[gene].mean()) if gene.any() else np.nan,
             "non-gene n": int((~gene).sum()), "MRR other": float(v[~gene].mean())} for n, v in rr.items()]
    out = pd.DataFrame(rows).set_index("model")
    if "dense_glove" in rr and gene.sum() > 1:
        for n, v in rr.items():
            if n != "dense_glove":
                d, lo, hi = paired_bootstrap(v[gene], rr["dense_glove"][gene], res.cfg["evaluation"]["n_boot"], res.cfg["seed"])
                out.loc[n, "dMRR vs glove (gene-heavy) [95% CI]"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    return out