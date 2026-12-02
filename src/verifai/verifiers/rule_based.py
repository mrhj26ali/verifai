"""Rule-based logistic regression verifier."""

from __future__ import annotations

import numpy as np
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.pipeline import Pipeline

from verifai.core.protocols import VerifierPort
from verifai.core.schemas import Claim, Evidence, Label, Verdict

# Direction words (raw forms, will be stemmed at module load)
_UP_RAW = [
    "increase", "increased", "increases", "increasing", "higher", "high",
    "more", "greater", "elevated", "elevate", "up", "upregulate", "upregulated",
    "raise", "raised", "rise", "enhance", "enhanced", "promote", "promotes",
    "improve", "improved", "induce", "induces", "accelerate", "activate",
    "activation", "gain",
]
_DOWN_RAW = [
    "decrease", "decreased", "decreases", "decreasing", "lower", "low",
    "less", "reduce", "reduced", "reduces", "reduction", "decline", "declined",
    "down", "downregulate", "downregulated", "inhibit", "inhibits", "inhibition",
    "suppress", "suppressed", "impair", "impaired", "loss", "fewer", "diminish",
    "attenuate", "delay", "block", "deficiency", "deficient",
]
_NEG_RAW = ["not", "no", "nor", "n't", "never", "without", "neither", "none", "cannot"]

# Pre-stem direction and negation words (matches the draft's approach)
_stemmer = PorterStemmer()
UP_WORDS = {_stemmer.stem(w.lower()) for w in _UP_RAW}
DOWN_WORDS = {_stemmer.stem(w.lower()) for w in _DOWN_RAW}
NEG_WORDS = set(_NEG_RAW)

# Feature names for the verifier
FEATS = [
    "sim1", "sim2", "gap", "doc_sim",
    "neg_claim", "neg_sent", "neg_mismatch",
    "dir_claim", "dir_sent", "dir_mismatch", "dir_match",
]


def _get_direction(text: str) -> int:
    """Compute direction score: +1 for up, -1 for down, 0 for neutral."""
    tokens = word_tokenize(text)
    stemmed = {_stemmer.stem(t.lower()) for t in tokens}
    up = sum(1 for s in stemmed if s in UP_WORDS)
    down = sum(1 for s in stemmed if s in DOWN_WORDS)
    return int(np.sign(up - down))


def _has_negation(text: str) -> int:
    """Check if text contains a negation cue."""
    tokens = word_tokenize(text.lower())
    return int(any(t in NEG_WORDS for t in tokens))


class RuleBasedVerifier:
    """Verifier using logistic regression on lexical clues.

    Features:
    - sim1, sim2, gap: sentence-level cosine similarities
    - doc_sim: abstract-level cosine similarity
    - neg_claim, neg_sent, neg_mismatch: negation cues
    - dir_claim, dir_sent, dir_mismatch, dir_match: direction cues
    """

    def __init__(self, model: Pipeline) -> None:
        self.model = model

    def verify(self, claim: Claim, evidence: list[Evidence]) -> Verdict:
        if not evidence:
            return Verdict(claim_id=claim.id, label=Label.NEI, confidence=1.0)

        top_ev = evidence[0]
        meta = top_ev.metadata

        # Extract features
        sim1 = meta.get("sim1", 0.0)
        sim2 = meta.get("sim2", 0.0)
        gap = meta.get("gap", sim1 - sim2)
        doc_sim = meta.get("doc_sim", sim1)

        neg_claim = _has_negation(claim.text)
        neg_sent = _has_negation(top_ev.text)
        neg_mismatch = int(neg_claim != neg_sent)

        dir_claim = _get_direction(claim.text)
        dir_sent = _get_direction(top_ev.text)
        dir_mismatch = int(dir_claim * dir_sent == -1)
        dir_match = int(dir_claim * dir_sent == 1 and dir_claim != 0)

        features = [
            sim1, sim2, gap, doc_sim,
            neg_claim, neg_sent, neg_mismatch,
            dir_claim, dir_sent, dir_mismatch, dir_match,
        ]

        # Predict
        pred = self.model.predict([features])[0]
        probs = self.model.predict_proba([features])[0]
        confidence = float(np.max(probs))

        label = Label.from_string(str(pred))
        return Verdict(
            claim_id=claim.id,
            label=label,
            confidence=confidence,
            evidence=tuple(evidence),
        )