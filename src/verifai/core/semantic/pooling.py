"""Word vectors -> text vector. Schemes: mean | idf | sif (+ optional first-component removal)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


class Pooler:
    def __init__(self, wv, scheme: str = "idf", sif_a: float = 1e-3, remove_pc=None):
        if scheme not in ("mean", "idf", "sif"):
            raise ValueError(f"Unknown pooling scheme '{scheme}'")
        self.wv, self.scheme, self.sif_a = wv, scheme, sif_a
        self.remove_pc = (scheme == "sif") if remove_pc is None else bool(remove_pc)
        self.n_docs, self.df, self.p, self.pc = 0, Counter(), {}, None

    def fit(self, tokenized, seed: int = 42, pc_sample: int = 20000):
        tf, df = Counter(), Counter()
        for d in tokenized.doc_ids:
            toks = tokenized.abstract_tokens(d)
            tf.update(toks)
            df.update(set(toks))
        total = float(sum(tf.values())) or 1.0
        self.n_docs, self.df = len(tokenized.doc_ids), df
        self.p = {t: c / total for t, c in tf.items()}
        if self.remove_pc:
            sents = [s for d in tokenized.doc_ids for s in tokenized.sents[d]]
            if len(sents) > pc_sample:
                rng = np.random.default_rng(seed)
                sents = [sents[i] for i in rng.choice(len(sents), pc_sample, replace=False)]
            raw = [v for v in (self._raw(s) for s in sents) if v is not None]
            if raw:
                u = np.linalg.svd(np.stack(raw), full_matrices=False)[2][0]
                self.pc = u / np.linalg.norm(u)
        return self

    def weight(self, token: str) -> float:
        if self.scheme == "mean":
            return 1.0
        if self.scheme == "idf":
            return math.log((self.n_docs + 1) / (self.df.get(token, 0) + 1)) + 1.0
        return self.sif_a / (self.sif_a + self.p.get(token, 0.0))

    def _raw(self, tokens):
        vecs, ws = [], []
        for t in tokens:
            v = self.wv.get(t)
            if v is not None:
                vecs.append(v)
                ws.append(self.weight(t))
        if not vecs:
            return None
        w = np.asarray(ws, dtype=np.float64)
        return (np.asarray(vecs, dtype=np.float64) * w[:, None]).sum(axis=0) / w.sum()

    def encode(self, tokens) -> np.ndarray:
        """L2-normalised pooled vector; the zero vector when no token has a vector."""
        v = self._raw(tokens)
        if v is None:
            return np.zeros(self.wv.dim, dtype=np.float32)
        if self.pc is not None:
            v = v - (v @ self.pc) * self.pc
        n = np.linalg.norm(v)
        return (v / n).astype(np.float32) if n > 1e-12 else np.zeros(self.wv.dim, dtype=np.float32)