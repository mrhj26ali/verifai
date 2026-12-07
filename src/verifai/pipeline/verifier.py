"""Three-stage pipeline: abstract retrieval -> sentence ranking -> label (features prepared here)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from verifai.evaluation.ranks import abstract_ranks, gold_sentence_columns, rank_of


@dataclass
class Prepared:
    claims: list
    S: np.ndarray            # primary abstract score matrix (n_claims x n_docs)
    top1: dict               # claim_id -> retrieved abstract id
    abs_ranks: dict          # claim_id -> rank of best gold abstract (claims with evidence)
    Xg: pd.DataFrame         # features on the gold (or cited) abstract
    Xr: pd.DataFrame         # features on the retrieved abstract
    y: np.ndarray            # true labels
    sent_info: pd.DataFrame  # abs_correct, sent_rank, sent_ok (retrieved abstract)


class SciFactVerifier:
    def __init__(self, res, abstract_scorer, sentence_scorer, builder, n_evidence: int = 2,
                 sent_target: str = "any"):
        self.res, self.abstract_scorer, self.sentence_scorer = res, abstract_scorer, sentence_scorer
        self.builder, self.n_evidence, self.sent_target = builder, n_evidence, sent_target

    @staticmethod
    def _gold_doc(c, top1):
        if c["gold_docs"]:
            return c["gold_docs"][0]
        if c["cited"]:
            return c["cited"][0]
        return top1[c["id"]]

    def prepare(self, claims) -> Prepared:
        res = self.res
        S = self.abstract_scorer.abstract_scores(claims)
        top1 = {c["id"]: res.doc_ids[int(j)] for c, j in zip(claims, S.argmax(axis=1))}
        gold = {c["id"]: self._gold_doc(c, top1) for c in claims}
        Xg, Xr = self.builder.build(claims, gold, S), self.builder.build(claims, top1, S)
        info = []
        for c in claims:
            d = top1[c["id"]]
            abs_ok, rank, ok = d in c["evidence"], np.nan, False
            if abs_ok:
                sc = self.sentence_scorer.sentence_scores(c, d)
                cols = gold_sentence_columns(c["evidence"][d], len(sc), self.sent_target)
                if cols:
                    rank = rank_of(sc, cols)
                    ok = rank <= 3
            info.append({"claim_id": c["id"], "abs_correct": abs_ok, "sent_rank": rank, "sent_ok": ok})
        return Prepared(list(claims), S, top1, abstract_ranks(S, claims, res.doc_pos), Xg, Xr,
                        np.array([c["label"] for c in claims], dtype=object),
                        pd.DataFrame(info).set_index("claim_id"))