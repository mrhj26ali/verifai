"""Stage 3 on TRAIN: forward selection of feature groups, class weighting, C, and the two-stage gate."""
from __future__ import annotations

import pandas as pd

from verifai.evaluation.compare import paired_bootstrap_stat, verdict
from verifai.evaluation.labels import label_metrics, macro_f1
from verifai.pipeline.labeling import cv_predict, three_way_factory, two_stage_factory


def _row(step, y, pa, pb, extra=None) -> dict:
    mA, mB = label_metrics(y, pa), label_metrics(y, pb)
    row = {"step": step, "Acc (A)": mA["acc"], "Macro-F1 (A)": mA["macro_f1"], "Acc (B)": mB["acc"],
           "Macro-F1 (B)": mB["macro_f1"], "CONTRADICT F1 (B)": mB["f1_CONTRADICT"], "NO INFO F1 (B)": mB["f1_NO INFO"]}
    row.update(extra or {})
    return row


def _delta(y, pb_new, pb_old, n_boot, seed):
    return paired_bootstrap_stat(lambda i: macro_f1(y[i], pb_new[i]), lambda i: macro_f1(y[i], pb_old[i]),
                                 len(y), n_boot, seed)


def candidate_groups(registry: dict) -> list:
    return [g for g in registry if g.startswith("sem_")] + [g for g in ("wordnet", "gate") if g in registry]


def forward_selection(res, prep, registry, base_groups, C=1.0, class_weight=None):
    ev, y = res.cfg["evaluation"], prep.y.astype(str)
    kept = list(base_groups)
    pa, cur = cv_predict(three_way_factory(registry, kept, C, class_weight, res.cfg["seed"]), prep, ev["cv_folds"], res.cfg["seed"])
    rows = [_row("foundation " + "+".join(kept), y, pa, cur, {"verdict": "baseline", "dF1(B) [95% CI]": "-"})]
    for g in candidate_groups(registry):
        pa2, pb2 = cv_predict(three_way_factory(registry, kept + [g], C, class_weight, res.cfg["seed"]), prep,
                              ev["cv_folds"], res.cfg["seed"])
        d, lo, hi = _delta(y, pb2, cur, ev["n_boot_f1"], res.cfg["seed"])
        v = verdict(lo, hi)
        rows.append(_row(f"+ {g}", y, pa2, pb2, {"verdict": v, "dF1(B) [95% CI]": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"}))
        if v == "keep":
            kept, cur = kept + [g], pb2
    return pd.DataFrame(rows).set_index("step"), kept


def tune_C(res, prep, registry, groups, class_weight=None):
    rows = []
    for C in res.cfg["labeling"]["C_grid"]:
        _, pb = cv_predict(three_way_factory(registry, groups, C, class_weight, res.cfg["seed"]), prep,
                           res.cfg["evaluation"]["cv_folds"], res.cfg["seed"])
        m = label_metrics(prep.y.astype(str), pb)
        rows.append({"C": C, "Acc (B)": m["acc"], "Macro-F1 (B)": m["macro_f1"]})
    table = pd.DataFrame(rows).set_index("C")
    best = max(rows, key=lambda r: (r["Macro-F1 (B)"], -r["C"]))["C"]
    return table, float(best)


def two_stage_groups(registry: dict, kept: list) -> tuple:
    gate = ["sim", "gate"] + [g for g in registry if g.startswith("sem_")]
    polarity = ["neg_lex", "dir_lex"] + [g for g in ("wordnet",) if g in registry]
    return gate, polarity


def compare_labelers(res, prep, registry, kept, C, class_weight_options):
    """Three-way (frozen cw), three-way variants and the two-stage gate, compared by paired bootstrap (B)."""
    seed, ev, lab = res.cfg["seed"], res.cfg["evaluation"], res.cfg["labeling"]
    y = prep.y.astype(str)
    gate_g, pol_g = two_stage_groups(registry, kept)
    systems = {"three-way (selected groups)": three_way_factory(registry, kept, C, None, seed)}
    for cw in class_weight_options:
        if cw is not None:
            systems[f"three-way, class_weight={cw}"] = three_way_factory(registry, kept, C, cw, seed)
    for cw in class_weight_options:
        name = "two-stage gate" + (f", class_weight={cw}" if cw else "")
        systems[name] = two_stage_factory(registry, gate_g, pol_g, C, C, cw, lab["two_stage"]["gate_train"],
                                          lab["two_stage"]["polarity_train"], lab["two_stage"]["tau_grid"], seed)
    preds = {n: cv_predict(f, prep, ev["cv_folds"], seed) for n, f in systems.items()}
    base = "three-way (selected groups)"
    rows = []
    for n, (pa, pb) in preds.items():
        extra = {"verdict": "baseline", "dF1(B) [95% CI]": "-"}
        if n != base:
            d, lo, hi = _delta(y, pb, preds[base][1], ev["n_boot_f1"], seed)
            extra = {"verdict": verdict(lo, hi), "dF1(B) [95% CI]": f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"}
        rows.append(_row(n, y, pa, pb, extra))
    return pd.DataFrame(rows).set_index("step"), (gate_g, pol_g)