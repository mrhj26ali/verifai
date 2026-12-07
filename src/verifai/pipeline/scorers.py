"""Scorers: each ranks abstracts (matrix) and the sentences of one abstract (vector).

Common interface: .name, .doc_ids, .abstract_scores(claims) -> (n_claims, n_docs),
.sentence_scores(claim, doc_id) -> (n_sentences,). Results are memoised.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from verifai.core.lexical import RECIPES, porter, unit_terms
from verifai.core.semantic.coverage import token_coverage
from verifai.core.semantic.fusion import fuse_matrices
from verifai.core.semantic.text_units import claim_tokens
from verifai.core.semantic.wordnet import tagged_lemmas


class BaseScorer:
    name = "base"

    def __init__(self):
        self._amemo, self._smemo = {}, {}

    def abstract_scores(self, claims) -> np.ndarray:
        key = tuple(c["id"] for c in claims)
        if key not in self._amemo:
            if len(self._amemo) >= 2:
                self._amemo.pop(next(iter(self._amemo)))
            self._amemo[key] = np.asarray(self._abstract(claims), dtype=np.float32)
        return self._amemo[key]

    def sentence_scores(self, claim, doc_id) -> np.ndarray:
        key = (claim["id"], doc_id)
        if key not in self._smemo:
            if len(self._smemo) > 50000:
                self._smemo.clear()
            self._smemo[key] = np.asarray(self._sentence(claim, doc_id), dtype=np.float64)
        return self._smemo[key]


class LexicalScorer(BaseScorer):
    """TF-IDF (foundation) or BM25 (reference baseline) over the frozen lexical recipes."""

    def __init__(self, res, abs_recipe, sent_recipe, abs_scorer="tfidf", sent_scorer="tfidf",
                 abs_k=(1.2, 0.75), sent_k=(1.2, 0.75), name="lexical"):
        super().__init__()
        self.name = name
        self.abs_index, self.sent_index = res.lexical_index(abs_recipe), res.lexical_index(sent_recipe)
        self.abs_r, self.sent_r = RECIPES[abs_recipe], RECIPES[sent_recipe]
        self.abs_scorer, self.sent_scorer, self.abs_k, self.sent_k = abs_scorer, sent_scorer, abs_k, sent_k
        self.doc_ids = self.abs_index.doc_ids

    def claim_terms(self, claim) -> list:
        return unit_terms(self.sent_r, text=claim["claim"])

    def _abstract(self, claims):
        q = [unit_terms(self.abs_r, text=c["claim"]) for c in claims]
        return self.abs_index.score_abstracts(q, self.abs_scorer, *self.abs_k)

    def _sentence(self, claim, doc_id):
        return self.sent_index.score_sentences(self.claim_terms(claim), doc_id, self.sent_scorer, *self.sent_k)


class LSAScorer(BaseScorer):
    def __init__(self, res, space, k: int, recipe: str | None = None, name="lsa"):
        super().__init__()
        self.name, self.space, self.k = name, space, int(k)
        self.recipe = RECIPES[recipe or res.cfg["semantic"]["lsa"]["recipe"]]
        self.doc_ids = space.index.doc_ids

    def _abstract(self, claims):
        return self.space.abstract_scores([unit_terms(self.recipe, text=c["claim"]) for c in claims], self.k)

    def _sentence(self, claim, doc_id):
        return self.space.sentence_scores(unit_terms(self.recipe, text=claim["claim"]), doc_id, self.k)


class DenseScorer(BaseScorer):
    def __init__(self, res, space, name: str):
        super().__init__()
        self.name, self.space, self.res = name, space, res
        emb = res.emb_cfg
        self.source, self.drop = emb["token_source"], emb["drop_stopwords"]
        self.doc_ids, self._vecs, self._toks = space.doc_ids, {}, {}

    def tokens(self, claim) -> list:
        if claim["id"] not in self._toks:
            self._toks[claim["id"]] = claim_tokens(claim["claim"], self.source,
                                                   self.res.claim_ann.get(claim["id"]), self.drop)
        return self._toks[claim["id"]]

    def _vec(self, claim) -> np.ndarray:
        if claim["id"] not in self._vecs:
            self._vecs[claim["id"]] = self.space.encode(self.tokens(claim))
        return self._vecs[claim["id"]]

    def coverage(self, claim) -> float:
        return token_coverage(self.tokens(claim), self.space.pooler.wv)

    def _abstract(self, claims):
        return self.space.abstract_scores(np.stack([self._vec(c) for c in claims]))

    def _sentence(self, claim, doc_id):
        return self.space.sentence_scores(self._vec(claim), doc_id)


class WordNetExpandScorer(BaseScorer):
    """TF-IDF with a down-weighted WordNet synonym expansion (only for monosemous / Lesk-resolved words)."""

    def __init__(self, res, tools, abs_recipe, sent_recipe, weight: float, name="wordnet"):
        super().__init__()
        self.name, self.res, self.tools, self.weight = name, res, tools, weight
        self.abs_index, self.sent_index = res.lexical_index(abs_recipe), res.lexical_index(sent_recipe)
        self.abs_r, self.sent_r = RECIPES[abs_recipe], RECIPES[sent_recipe]
        self.doc_ids, self._exp = self.abs_index.doc_ids, {}

    def expansion(self, claim) -> list:
        if claim["id"] not in self._exp:
            ann = self.res.claim_ann.get(claim["id"])
            self._exp[claim["id"]] = self.tools.expand(tagged_lemmas([ann])) if ann else []
        return self._exp[claim["id"]]

    def _query(self, index, recipe, claim):
        base = unit_terms(recipe, text=claim["claim"])
        q = index.tfidf.transform(index.vec.transform([base]).astype(np.float64))
        exp = [porter(t) for t in self.expansion(claim)]
        if exp:
            q = q + self.weight * index.tfidf.transform(index.vec.transform([exp]).astype(np.float64))
        return normalize(q)

    def _abstract(self, claims):
        Q = sp.vstack([self._query(self.abs_index, self.abs_r, c) for c in claims])
        return (Q @ self.abs_index.Xt.T).toarray()

    def _sentence(self, claim, doc_id):
        idx = self.sent_index
        sents = idx.sent_terms[doc_id]
        if not sents:
            return np.zeros(0)
        S = idx.tfidf.transform(idx.vec.transform(sents).astype(np.float64))
        return (S @ self._query(idx, self.sent_r, claim).T).toarray().ravel()


class HybridScorer(BaseScorer):
    """Weighted z-score or RRF fusion of component scorers."""

    def __init__(self, components: dict, weights: dict, method="zscore", rrf_k=60):
        super().__init__()
        self.components, self.weights, self.method, self.rrf_k = components, weights, method, rrf_k
        self.name = "hybrid(" + "+".join(f"{n}:{weights[n]:.2f}" for n in components) + f"|{method})"
        ids = [c.doc_ids for c in components.values()]
        if any(i != ids[0] for i in ids):
            raise ValueError("Hybrid components must share the same abstract ordering")
        self.doc_ids = ids[0]

    def _w(self):
        return [self.weights[n] for n in self.components]

    def _abstract(self, claims):
        mats = [c.abstract_scores(claims) for c in self.components.values()]
        return fuse_matrices(mats, self._w(), self.method, self.rrf_k)

    def _sentence(self, claim, doc_id):
        vecs = [c.sentence_scores(claim, doc_id)[None, :] for c in self.components.values()]
        if vecs[0].shape[1] == 0:
            return np.zeros(0)
        return fuse_matrices(vecs, self._w(), self.method, self.rrf_k)[0]