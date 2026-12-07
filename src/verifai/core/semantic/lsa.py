"""LSA: truncated SVD of the frozen TF-IDF matrix. Fit once at max_k; smaller k are column prefixes."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class LSASpace:
    def __init__(self, index, max_k: int = 500, n_iter: int = 7, seed: int = 42):
        """index: a lexical RetrievalIndex (TF-IDF matrix `Xt`, `vec`, `tfidf`, `sent_terms`)."""
        self.index = index
        self.max_k = int(min(max_k, min(index.Xt.shape) - 1))
        self.svd = TruncatedSVD(n_components=self.max_k, n_iter=n_iter, random_state=seed)
        self.Z = self.svd.fit_transform(index.Xt)             # documents x max_k  (U * Sigma)
        self._abs, self._sent = {}, {}

    def _k(self, k: int) -> int:
        return int(min(k, self.max_k))

    def abstract_matrix(self, k: int) -> np.ndarray:
        k = self._k(k)
        if k not in self._abs:
            self._abs[k] = normalize(self.Z[:, :k])
        return self._abs[k]

    def _project(self, term_lists) -> np.ndarray:
        X = self.index.tfidf.transform(self.index.vec.transform(term_lists).astype(np.float64))
        return self.svd.transform(X)

    def encode_terms(self, term_lists, k: int) -> np.ndarray:
        return normalize(self._project(term_lists)[:, : self._k(k)])

    def abstract_scores(self, term_lists, k: int) -> np.ndarray:
        return self.encode_terms(term_lists, k) @ self.abstract_matrix(k).T

    def sentence_scores(self, query_terms, doc_id, k: int) -> np.ndarray:
        if doc_id not in self._sent:
            sents = self.index.sent_terms[doc_id]
            self._sent[doc_id] = self._project(sents) if sents else np.zeros((0, self.max_k))
        S = normalize(self._sent[doc_id][:, : self._k(k)])
        return S @ self.encode_terms([query_terms], k)[0]