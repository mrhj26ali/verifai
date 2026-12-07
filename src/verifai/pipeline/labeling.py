"""Label classifiers: frozen three-way logistic regression, and a two-stage (NO INFO gate) variant."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from verifai.constants import NO_INFO
from verifai.pipeline.feature_groups import columns_for


def make_model(C: float = 1.0, class_weight=None, seed: int = 0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=seed))


class ThreeWayLabeler:
    def __init__(self, columns, C=1.0, class_weight=None, seed=0):
        self.columns, self.C, self.class_weight, self.seed = list(columns), C, class_weight, seed

    def fit(self, Xg, Xr, y):
        self.model = make_model(self.C, self.class_weight, self.seed).fit(Xg[self.columns].values, np.asarray(y, dtype=str))
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X[self.columns].values)).astype(str)


class TwoStageLabeler:
    """Stage A: enough-info gate (threshold tau chosen by inner CV). Stage B: SUPPORT vs CONTRADICT."""

    def __init__(self, gate_columns, polarity_columns, C_gate=1.0, C_pol=1.0, class_weight=None,
                 gate_train="retrieved", polarity_train="gold", tau_grid=(0.3, 0.4, 0.5, 0.6, 0.7),
                 inner_splits=5, seed=0):
        self.gate_columns, self.polarity_columns = list(gate_columns), list(polarity_columns)
        self.C_gate, self.C_pol, self.class_weight = C_gate, C_pol, class_weight
        self.gate_train, self.polarity_train = gate_train, polarity_train
        self.tau_grid, self.inner_splits, self.seed = tau_grid, inner_splits, seed

    def fit(self, Xg, Xr, y):
        y = np.asarray(y, dtype=str)
        has = y != NO_INFO
        Xgate = (Xr if self.gate_train == "retrieved" else Xg)[self.gate_columns].values
        n_splits = int(min(self.inner_splits, has.sum(), (~has).sum()))
        gate = make_model(self.C_gate, self.class_weight, self.seed)
        skf = StratifiedKFold(n_splits=max(2, n_splits), shuffle=True, random_state=self.seed)
        oof = cross_val_predict(gate, Xgate, has, cv=skf, method="predict_proba")[:, 1]
        scores = [f1_score(has, oof >= t, average="macro", zero_division=0) for t in self.tau_grid]
        self.tau = float(self.tau_grid[int(np.argmax(scores))])
        self.gate = make_model(self.C_gate, self.class_weight, self.seed).fit(Xgate, has)
        Xpol = (Xg if self.polarity_train == "gold" else Xr)[self.polarity_columns].values
        self.polarity = make_model(self.C_pol, self.class_weight, self.seed).fit(Xpol[has], y[has])
        self._true_col = list(self.gate.classes_).index(True)
        return self

    def predict(self, X):
        p = self.gate.predict_proba(X[self.gate_columns].values)[:, self._true_col]
        pol = np.asarray(self.polarity.predict(X[self.polarity_columns].values)).astype(str)
        return np.where(p >= self.tau, pol, NO_INFO)


def three_way_factory(registry, groups, C=1.0, class_weight=None, seed=0):
    cols = columns_for(groups, registry)
    return lambda: ThreeWayLabeler(cols, C, class_weight, seed)


def two_stage_factory(registry, gate_groups, polarity_groups, C_gate=1.0, C_pol=1.0, class_weight=None,
                      gate_train="retrieved", polarity_train="gold", tau_grid=(0.3, 0.5, 0.7), seed=0):
    g, p = columns_for(gate_groups, registry), columns_for(polarity_groups, registry)
    return lambda: TwoStageLabeler(g, p, C_gate, C_pol, class_weight, gate_train, polarity_train, tau_grid, seed=seed)


def cv_predict(factory, prep, n_splits: int = 5, seed: int = 0):
    """Stratified CV. Returns (predictions with gold-abstract features = A, retrieved-abstract features = B)."""
    y = prep.y.astype(str)
    pa, pb = np.empty(len(y), dtype=object), np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
        lab = factory().fit(prep.Xg.iloc[tr], prep.Xr.iloc[tr], y[tr])
        pa[te], pb[te] = lab.predict(prep.Xg.iloc[te]), lab.predict(prep.Xr.iloc[te])
    return pa.astype(str), pb.astype(str)


def fit_predict(factory, prep_train, prep_eval):
    lab = factory().fit(prep_train.Xg, prep_train.Xr, prep_train.y.astype(str))
    return lab.predict(prep_eval.Xg), lab.predict(prep_eval.Xr)