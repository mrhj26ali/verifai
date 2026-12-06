"""Unified 3-stage verification pipeline."""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any
from verifai.utils.metrics import rank_of


@dataclass
class Prepared:
    """Container for the outputs of the retrieval + feature extraction stages."""
    claims: list[dict]
    S: np.ndarray                # abstract score matrix (n_claims, n_docs)
    top1: dict                   # claim_id -> retrieved doc_id
    abs_ranks: dict              # claim_id -> rank of best gold doc
    Xr: pd.DataFrame             # features on retrieved abstract
    y: np.ndarray                # true labels
    sent_info: pd.DataFrame      # sentence ranking info


class SciFactVerifier:
    """
    End-to-end pipeline: retrieve abstract -> rank sentences -> classify.

    The retriever, feature extractor, and classifier are pluggable.
    Phase 1 uses lexical (TF-IDF); Phase 2 uses lexical (BM25);
    Phase 3 uses semantic (LSA/embeddings/hybrid) over the frozen BM25 baseline.
    """
    def __init__(
        self, retriever: Any, feature_extractor: Any,
        classifier: Any, n_evidence: int = 2,
    ):
        self.retriever = retriever
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.n_evidence = n_evidence

    def prepare(self, claims: list[dict], corpus: dict) -> Prepared:
        """Run retrieval and feature extraction (Stages 1 & 2)."""
        S = self.retriever.score_abstracts(claims, corpus)
        top_cols = np.argmax(S, axis=1)
        doc_ids = sorted(corpus.keys())
        top1 = {c["id"]: doc_ids[int(j)] for c, j in zip(claims, top_cols)}

        abs_ranks = {}
        for i, c in enumerate(claims):
            if not c.get("has_evidence"):
                continue
            cols = [doc_ids.index(d) for d in c["gold_docs"] if d in doc_ids]
            if cols:
                abs_ranks[c["id"]] = rank_of(S[i], cols)

        info_rows = []
        evidence_sents = []
        for c in claims:
            d_id = top1[c["id"]]
            sent_scores = self.retriever.score_sentences(c, d_id, corpus)
            top_sents = np.argsort(-sent_scores, kind="stable")[: self.n_evidence]
            evidence_sents.append([corpus[d_id]["sents"][j] for j in top_sents])

            abs_ok = d_id in c.get("evidence", {})
            sent_ok = False
            if abs_ok:
                gold_sents = c["evidence"][d_id]
                top3 = np.argsort(-sent_scores, kind="stable")[:3]
                sent_ok = any(gs in top3 for gs in gold_sents)
            info_rows.append({
                "claim_id": c["id"],
                "abs_correct": abs_ok,
                "sent_ok": sent_ok,
            })

        Xr = self.feature_extractor.extract(claims, evidence_sents, S, corpus)
        y = np.array([c["label"] for c in claims], dtype=object)

        return Prepared(
            claims=claims, S=S, top1=top1, abs_ranks=abs_ranks,
            Xr=Xr, y=y,
            sent_info=pd.DataFrame(info_rows).set_index("claim_id"),
        )

    def predict(self, prep: Prepared) -> np.ndarray:
        """Stage 3: classification."""
        return self.classifier.predict(prep.Xr)