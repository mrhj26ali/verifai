"""Frozen-config evaluation: the ascending ladder S0..S4 plus a BM25 reference row, scored once on DEV."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from verifai.evaluation.compare import paired_bootstrap_stat, verdict
from verifai.evaluation.labels import label_metrics, macro_f1
from verifai.evaluation.ranks import sentence_ranks, summarize_ranks
from verifai.evaluation.taxonomy import error_taxonomy, funnel_counts
from verifai.pipeline.factory import make_verifier
from verifai.pipeline.labeling import fit_predict, three_way_factory, two_stage_factory

LEXICAL = {"components": {"lexical": 1.0}, "method": "zscore"}


def system_definitions(res, frozen: dict) -> dict:
    fg = res.cfg["foundation"]["feature_groups"]
    lab, absf, sentf = frozen["labeling"], frozen["abstract_fusion"], frozen["sentence_fusion"]
    return {
        "S0 Phase 2 frozen (lexical)": dict(abs=LEXICAL, sent=LEXICAL, groups=fg, kind="foundation"),
        "S1 + semantic abstract retrieval": dict(abs=absf, sent=LEXICAL, groups=fg, kind="foundation"),
        "S2 + semantic sentence ranking": dict(abs=absf, sent=sentf, groups=fg, kind="foundation"),
        "S3 + semantic label features": dict(abs=absf, sent=sentf, groups=lab["groups"], kind="three_way"),
        "S4 + two-stage NO INFO gate": dict(abs=absf, sent=sentf, groups=lab["groups"],
                                            kind="two_stage" if lab["two_stage"]["enabled"] else "three_way"),
    }


def reference_definitions(res) -> dict:
    bm = {"components": {"bm25_ref": 1.0}, "method": "zscore"}
    return {"R1 BM25 retrieval + frozen labeler (reference)":
            dict(abs=bm, sent=bm, groups=res.cfg["foundation"]["feature_groups"], kind="foundation")}


def _factory(res, spec, registry, lab):
    seed, f = res.cfg["seed"], res.cfg["foundation"]["classifier"]
    if spec["kind"] == "foundation":
        return three_way_factory(registry, spec["groups"], f["C"], f["class_weight"], seed)
    if spec["kind"] == "three_way":
        return three_way_factory(registry, spec["groups"], lab["C"], lab["class_weight"], seed)
    ts = lab["two_stage"]
    return two_stage_factory(registry, ts["gate_groups"], ts["polarity_groups"], lab["C"], lab["C"],
                             lab["class_weight"], ts["gate_train"], ts["polarity_train"], ts["tau_grid"], seed)


def run_systems(res, scorers, defs: dict, frozen: dict, train, dev) -> dict:
    cache, results = {}, {}
    for name, spec in defs.items():
        key = json.dumps([spec["abs"], spec["sent"]], sort_keys=True)
        if key not in cache:
            ver = make_verifier(res, scorers, spec["abs"], spec["sent"])
            cache[key] = (ver, ver.prepare(train), ver.prepare(dev))
        ver, prep_tr, prep_dev = cache[key]
        factory = _factory(res, spec, ver.builder.registry, frozen["labeling"])
        pa, pb = fit_predict(factory, prep_tr, prep_dev)
        tax = error_taxonomy(prep_dev, pb)
        results[name] = {"prep": prep_dev, "pa": pa, "pb": pb, "tax": tax, "funnel": funnel_counts(tax),
                         "verifier": ver}
    return results


def summary_table(results: dict, n_boot: int, seed: int) -> pd.DataFrame:
    names = list(results)
    first = results[names[0]]
    y = first["prep"].y.astype(str)
    rows = []
    for n in names:
        r = results[n]
        mA, mB = label_metrics(y, r["pa"]), label_metrics(y, r["pb"])
        ab = summarize_ranks(r["prep"].abs_ranks)
        row = {"system": n, "abs Top-1": ab["Top-1"], "abs MRR": ab["MRR"], "Acc (A)": mA["acc"],
               "Macro-F1 (A)": mA["macro_f1"], "Acc (B)": mB["acc"], "Macro-F1 (B)": mB["macro_f1"],
               "CONTRADICT F1 (B)": mB["f1_CONTRADICT"], "NO INFO F1 (B)": mB["f1_NO INFO"],
               "fully correct": f"{r['funnel']['+ correct label']}/{r['funnel']['claims with evidence']}"}
        if n == names[0]:
            row.update({"dF1(B) vs S0 [95% CI]": "-", "verdict": "baseline"})
        else:
            d, lo, hi = paired_bootstrap_stat(lambda i, p=r["pb"]: macro_f1(y[i], p[i]),
                                              lambda i, p=first["pb"]: macro_f1(y[i], p[i]), len(y), n_boot, seed)
            row.update({"dF1(B) vs S0 [95% CI]": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", "verdict": verdict(lo, hi)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("system")


def reproduction_check(res, scorers, dev) -> pd.DataFrame:
    """The foundation (S0 retrieval) must reproduce the frozen Phase 2 dev numbers."""
    ev = [c for c in dev if c["has_evidence"]]
    from verifai.evaluation.ranks import abstract_ranks
    ab = summarize_ranks(abstract_ranks(scorers["lexical"].abstract_scores(ev), ev, res.doc_pos))
    se = summarize_ranks(sentence_ranks(scorers["lexical"], ev, res.cfg["foundation"]["sent_target"]))
    ref = res.cfg["phase2_reference_dev"]
    return pd.DataFrame([
        {"quantity": "abstract Top-1", "Phase 2": ref["abstract"]["top1"], "reproduced": ab["Top-1"]},
        {"quantity": "abstract MRR", "Phase 2": ref["abstract"]["mrr"], "reproduced": ab["MRR"]},
        {"quantity": "sentence Top-1", "Phase 2": ref["sentence"]["top1"], "reproduced": se["Top-1"]},
        {"quantity": "sentence Top-3", "Phase 2": ref["sentence"]["top3"], "reproduced": se["Top-3"]},
        {"quantity": "sentence MRR", "Phase 2": ref["sentence"]["mrr"], "reproduced": se["MRR"]},
    ]).set_index("quantity")


def error_breakdown(results: dict) -> pd.DataFrame:
    cats = ["Correct label", "Retrieval error", "Sentence error", "Interpretation error", "Verdict given on NO INFO"]
    return pd.DataFrame({n: r["tax"]["category"].value_counts() for n, r in results.items()}).reindex(cats).fillna(0).astype(int)