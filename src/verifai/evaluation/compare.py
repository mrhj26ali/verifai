"""Bootstrap confidence intervals and ladder comparison tables with verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0):
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_boot, seed)


def paired_bootstrap_stat(fn_a, fn_b, n: int, n_boot: int = 1000, seed: int = 0):
    """Point estimate and 95% CI of fn_a - fn_b on the same resampled indices."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = fn_a(idx) - fn_b(idx)
    full = np.arange(n)
    return float(fn_a(full) - fn_b(full)), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def verdict(lo: float, hi: float) -> str:
    return "keep" if lo > 0 else ("worse" if hi < 0 else "no effect")


def compare_ranks(rank_dicts: dict, baseline: str, ks=(1, 3, 10), n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    keys = sorted(set.intersection(*[set(r) for r in rank_dicts.values()]), key=str)
    base_rr = 1.0 / np.array([rank_dicts[baseline][k] for k in keys], dtype=float)
    rows = []
    for name, ranks in rank_dicts.items():
        arr = np.array([ranks[k] for k in keys], dtype=float)
        rr = 1.0 / arr
        m, lo, hi = bootstrap_ci(rr, n_boot, seed)
        row = {"system": name, "n": len(keys), **{f"Top-{k}": float((arr <= k).mean()) for k in ks},
               "MRR": m, "MRR_lo": lo, "MRR_hi": hi}
        if name == baseline:
            row.update(dMRR=0.0, dMRR_lo=0.0, dMRR_hi=0.0, verdict="baseline")
        else:
            d, dl, dh = paired_bootstrap(rr, base_rr, n_boot, seed)
            row.update(dMRR=d, dMRR_lo=dl, dMRR_hi=dh, verdict=verdict(dl, dh))
        rows.append(row)
    return pd.DataFrame(rows).set_index("system")


def select_best(table: pd.DataFrame, baseline: str) -> str:
    """Best-MRR system whose gain over the baseline is significant (CI above zero); else the baseline."""
    keep = table[table["verdict"] == "keep"]
    return baseline if keep.empty else str(keep["MRR"].idxmax())


def format_ranks(table: pd.DataFrame, ks=(1, 3, 10)) -> pd.DataFrame:
    out = pd.DataFrame(index=table.index)
    out["n"] = table["n"]
    for k in ks:
        out[f"Top-{k}"] = table[f"Top-{k}"].map("{:.1%}".format)
    out["MRR [95% CI]"] = [f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in zip(table["MRR"], table["MRR_lo"], table["MRR_hi"])]
    out["dMRR [95% CI]"] = [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in zip(table["dMRR"], table["dMRR_lo"], table["dMRR_hi"])]
    out["verdict"] = table["verdict"]
    return out