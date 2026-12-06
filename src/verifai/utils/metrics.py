"""Evaluation metrics, statistical tests, and error taxonomy for SciFact."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABELS = ["SUPPORT", "CONTRADICT", "NO INFO"]

def rank_of(scores: np.ndarray, cols: list[int]) -> int:
    """1-based rank of the best-placed column in `cols` (stable tie-breaking)."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order))
    return int(pos[list(cols)].min()) + 1

def summarize_ranks(ranks: dict, ks: tuple = (1, 3, 10)) -> dict:
    """Compute Top-K and MRR from a dictionary of ranks."""
    r = np.asarray(list(ranks.values()), dtype=float)
    out = {"n": int(len(r))}
    for k in ks:
        out[f"Top-{k}"] = float((r <= k).mean()) if len(r) else float("nan")
    out["MRR"] = float((1.0 / r).mean()) if len(r) else float("nan")
    return out

def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05):
    """Compute bootstrap confidence interval for the mean."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))

def paired_bootstrap_stat(fn_a, fn_b, n: int, n_boot: int = 1000, seed: int = 42):
    """CI for fn_a - fn_b evaluated on the same resampled indices."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = fn_a(idx) - fn_b(idx)
    full_idx = np.arange(n)
    point = float(fn_a(full_idx) - fn_b(full_idx))
    return point, float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))

def label_metrics(y_true, y_pred) -> dict:
    """Compute accuracy and macro-F1 for the 3-way classification."""
    f1s = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    out = {"acc": float(accuracy_score(y_true, y_pred)), "macro_f1": float(np.mean(f1s))}
    for lab, f in zip(LABELS, f1s):
        out[f"f1_{lab}"] = float(f)
    return out

def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))

def error_taxonomy(prep, pred):
    """First failing stage per claim (Phase 1 definition)."""
    info = prep.sent_info
    rows = []
    for c, p in zip(prep.claims, pred):
        true = c["label"]
        abs_ok = bool(info.at[c["id"], "abs_correct"])
        sent_ok = bool(info.at[c["id"], "sent_ok"])
        if true == "NO INFO":
            cat = "Correct label" if p == "NO INFO" else "Verdict given on NO INFO"
        elif p == true:
            cat = "Correct label"
        elif not abs_ok:
            cat = "Retrieval error"
        elif not sent_ok:
            cat = "Sentence error"
        else:
            cat = "Interpretation error"
        rows.append({"claim_id": c["id"], "label": true, "pred": p, "category": cat,
                     "abs_correct": abs_ok, "sent_ok": sent_ok})
    return pd.DataFrame(rows)

def funnel_counts(tax):
    ev = tax[tax["label"] != "NO INFO"]
    a = ev["abs_correct"].astype(bool)
    s = a & ev["sent_ok"].astype(bool)
    lab = s & (ev["pred"] == ev["label"])
    return {
        "claims with evidence": int(len(ev)),
        "abstract ranked first": int(a.sum()),
        "+ sentence in top-3": int(s.sum()),
        "+ correct label": int(lab.sum()),
    }