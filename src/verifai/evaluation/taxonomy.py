"""First failing stage per claim (Phase 1 definition) and the evidence funnel."""
from __future__ import annotations

import pandas as pd

from verifai.constants import NO_INFO


def error_taxonomy(prep, pred) -> pd.DataFrame:
    info, rows = prep.sent_info, []
    for c, p in zip(prep.claims, pred):
        true = c["label"]
        abs_ok, sent_ok = bool(info.at[c["id"], "abs_correct"]), bool(info.at[c["id"], "sent_ok"])
        if true == NO_INFO:
            cat = "Correct label" if p == NO_INFO else "Verdict given on NO INFO"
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


def funnel_counts(tax: pd.DataFrame) -> dict:
    ev = tax[tax["label"] != NO_INFO]
    a = ev["abs_correct"].astype(bool)
    s = a & ev["sent_ok"].astype(bool)
    lab = s & (ev["pred"] == ev["label"])
    return {"claims with evidence": int(len(ev)), "abstract ranked first": int(a.sum()),
            "+ sentence in top-3": int(s.sum()), "+ correct label": int(lab.sum())}