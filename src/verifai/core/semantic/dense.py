"""Dense semantic space: pooled word vectors for every abstract (title+abstract) and sentence."""
from __future__ import annotations

import numpy as np


class DenseSpace:
    def __init__(self, name, pooler, doc_ids, abstract_matrix, sent_matrix, slices):
        self.name, self.pooler, self.doc_ids = name, pooler, list(doc_ids)
        self.A, self.S, self.slices = abstract_matrix, sent_matrix, slices

    @classmethod
    def build(cls, name, pooler, tokenized):
        ids = list(tokenized.doc_ids)
        A = np.stack([pooler.encode(tokenized.abstract_tokens(d)) for d in ids]).astype(np.float32)
        rows, slices, start = [], {}, 0
        for d in ids:
            vecs = [pooler.encode(s) for s in tokenized.sents[d]]
            slices[d] = (start, start + len(vecs))
            rows.extend(vecs)
            start += len(vecs)
        S = np.stack(rows).astype(np.float32) if rows else np.zeros((0, A.shape[1]), np.float32)
        return cls(name, pooler, ids, A, S, slices)

    def encode(self, tokens) -> np.ndarray:
        return self.pooler.encode(tokens)

    def abstract_scores(self, queries: np.ndarray) -> np.ndarray:
        return np.asarray(queries, dtype=np.float32) @ self.A.T

    def sentence_scores(self, query: np.ndarray, doc_id) -> np.ndarray:
        a, b = self.slices[doc_id]
        return self.S[a:b] @ query