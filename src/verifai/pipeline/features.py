"""Feature table for the label stage: lexical (frozen) + optional syntactic + semantic groups."""
from __future__ import annotations

import numpy as np
import pandas as pd

from verifai.core.lexical import lexical_features
from verifai.core.semantic.fusion import zscore_rows
from verifai.core.semantic.wordnet import tagged_lemmas
from verifai.core.syntactic import dir_dep_features, ent_features, neg_dep_features, svo_features
from verifai.pipeline.feature_groups import build_registry


class FeatureBuilder:
    def __init__(self, res, evidence_scorer, lexical, spaces: dict, n_evidence: int = 2,
                 wordnet=None, use_syntactic: bool = False):
        self.res, self.evidence_scorer, self.lexical, self.spaces = res, evidence_scorer, lexical, spaces
        self.n_evidence, self.wordnet = n_evidence, wordnet
        self.use_syntactic = bool(use_syntactic and res.has_ann)
        dense = {n for n, s in spaces.items() if hasattr(s, "coverage")}
        self.registry = build_registry(list(spaces), dense, wordnet is not None and res.has_ann, self.use_syntactic)

    def _evidence(self, claim, doc_id) -> list:
        sc = self.evidence_scorer.sentence_scores(claim, doc_id)
        return [int(j) for j in np.argsort(-sc, kind="stable")[: self.n_evidence]] if len(sc) else []

    def build(self, claims, doc_for_claim: dict, primary: np.ndarray) -> pd.DataFrame:
        res = self.res
        lexS = self.lexical.abstract_scores(claims)
        spaceS = {n: s.abstract_scores(claims) for n, s in self.spaces.items()}
        Zp = zscore_rows(primary)
        rows = []
        for i, c in enumerate(claims):
            doc_id = doc_for_claim[c["id"]]
            col = res.doc_pos.get(doc_id)
            ev_idx = self._evidence(c, doc_id)
            row = {"claim_id": c["id"], "doc_id": doc_id}

            # --- sim (lexical, Phase 2 definition) ---------------------------------------
            lsc = self.lexical.sentence_scores(c, doc_id)
            top = lsc[ev_idx] if ev_idx else np.array([0.0])
            srt = np.sort(lsc)[::-1] if len(lsc) else np.array([0.0])
            row["sim_top1"], row["sim_mean"] = float(top[0]), float(top.mean())
            row["sim_gap"] = float(srt[0] - srt[1]) if len(srt) > 1 else float(srt[0])
            row["abs_score_norm"] = float(lexS[i, col] / (lexS[i].max() + 1e-12)) if col is not None else 0.0
            q_uni = {t for t in self.lexical.claim_terms(c) if " " not in t}
            e_uni = {t for j in ev_idx for t in self.lexical.sent_index.sent_terms[doc_id][j] if " " not in t}
            row["overlap_frac"] = len(q_uni & e_uni) / len(q_uni) if q_uni else 0.0

            ev_texts = [res.corpus[doc_id]["sents"][j] for j in ev_idx]
            row.update(lexical_features(c["claim"], ev_texts))

            # --- syntactic (optional, Phase 2 toolkit) -----------------------------------
            if self.use_syntactic:
                c_ann, e_anns = res.claim_ann[c["id"]], [res.doc_ann[doc_id][j] for j in ev_idx]
                row.update(neg_dep_features([c_ann], e_anns))
                row.update(svo_features([c_ann], e_anns))
                row.update(ent_features(c_ann, e_anns))
                row.update(dir_dep_features([c_ann], e_anns))

            # --- semantic spaces -----------------------------------------------------------
            for name, scorer in self.spaces.items():
                ssc = scorer.sentence_scores(c, doc_id)
                ssrt = np.sort(ssc)[::-1] if len(ssc) else np.array([0.0])
                row[f"{name}_top1"] = float(ssc[ev_idx].max()) if ev_idx else 0.0
                row[f"{name}_mean"] = float(ssc[ev_idx].mean()) if ev_idx else 0.0
                row[f"{name}_gap"] = float(ssrt[0] - ssrt[1]) if len(ssrt) > 1 else float(ssrt[0])
                row[f"{name}_doc"] = float(spaceS[name][i, col]) if col is not None else 0.0
                row[f"{name}_doc_margin"] = float(spaceS[name][i, col] - spaceS[name][i].max()) if col is not None else 0.0
                if hasattr(scorer, "coverage"):
                    row[f"{name}_cov"] = float(scorer.coverage(c))

            # --- WordNet (needs lemma + POS from the Stanza cache) --------------------------
            if "wordnet" in self.registry:
                c_tag = tagged_lemmas([res.claim_ann[c["id"]]])
                e_tag = tagged_lemmas([res.doc_ann[doc_id][j] for j in ev_idx])
                row.update(self.wordnet.pair_features(c_tag, e_tag))

            # --- NO INFO gate signals from the primary (fused) abstract retrieval ----------
            if col is not None:
                second = np.partition(Zp[i], -2)[-2] if Zp.shape[1] > 1 else 0.0
                row["gate_abs_z"] = float(Zp[i, col])
                row["gate_abs_margin"] = float(Zp[i].max() - second)
                row["gate_rank_log"] = float(np.log1p((primary[i] > primary[i, col]).sum()))
            else:
                row.update(gate_abs_z=0.0, gate_abs_margin=0.0, gate_rank_log=0.0)
            rows.append(row)
        return pd.DataFrame(rows).set_index("claim_id")