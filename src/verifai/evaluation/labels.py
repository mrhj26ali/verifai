from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score

from verifai.constants import LABELS


def label_metrics(y_true, y_pred) -> dict:
    f1s = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    out = {"acc": float(accuracy_score(y_true, y_pred)), "macro_f1": float(f1s.mean())}
    out.update({f"f1_{lab}": float(f) for lab, f in zip(LABELS, f1s)})
    return out


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))