"""Rule-based logistic regression verifier."""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline

from verifai.core.protocols import VerifierPort
from verifai.core.schemas import Claim, Evidence, Label, Verdict

# Pre-stemmed direction words (simplified for Phase 1)
UP_WORDS = {"increas", "higher", "more", "greater", "elevat", "upregulat", "rais", "rise", "enhanc", "promot", "improv", "induc", "accelerat", "activat", "gain"}
DOWN_WORDS = {"decreas", "lower", "less", "reduc", "reduction", "declin", "downregulat", "inhibit", "suppress", "impair", "loss", "fewer", "diminish", "attenuat", "delay", "block", "defici"}
NEG_WORDS = {"not", "no", "nor", "n't", "never", "without", "neither", "none", "cannot"}

def _stem_simple(word: str) -> str:
    # Very basic stemmer for direction words to avoid NLTK dependency in verifier
    if word.endswith(("ing", "ed", "s", "ion", "ate")):
        return word[:-3] if len(word) > 4 else word
    return word

def _get_direction(text: str) -> int:
    tokens = [t.lower() for t in text.replace("'", " '").split()]
    stemmed = [_stem_simple(t) for t in tokens]
    up = sum(1 for t in stemmed if any(u in t or t in u for u in UP_WORDS))
    down = sum(1 for t in stemmed if any(d in t or t in d for d in DOWN_WORDS))
    return int(np.sign(up - down))

def _has_negation(text: str) -> int:
    tokens = [t.lower() for t in text.replace("'", " '").split()]
    return int(any(t in NEG_WORDS or t == "n't" for t in tokens))

class RuleBasedVerifier:
    """Verifier using logistic regression on lexical clues."""
    
    def __init__(self, model: Pipeline):
        self.model = model

    def verify(self, claim: Claim, evidence: list[Evidence]) -> Verdict:
        if not evidence:
            return Verdict(claim_id=claim.id, label=Label.NEI, confidence=1.0)
        
        top_ev = evidence[0]
        meta = top_ev.metadata
        
        # Extract features matching the notebook
        sim1 = meta.get("sim1", 0.0)
        sim2 = meta.get("sim2", 0.0)
        gap = meta.get("gap", sim1 - sim2)
        doc_sim = meta.get("doc_sim", sim1) # Fallback to sim1 if doc_sim not computed
        
        neg_claim = _has_negation(claim.text)
        neg_sent = _has_negation(top_ev.text)
        neg_mismatch = int(neg_claim != neg_sent)
        
        dir_claim = _get_direction(claim.text)
        dir_sent = _get_direction(top_ev.text)
        dir_mismatch = int(dir_claim * dir_sent == -1)
        dir_match = int(dir_claim * dir_sent == 1 and dir_claim != 0)
        
        features = [sim1, sim2, gap, doc_sim, neg_claim, neg_sent, neg_mismatch, dir_claim, dir_sent, dir_mismatch, dir_match]
        
        # Predict
        pred = self.model.predict([features])[0]
        probs = self.model.predict_proba([features])[0]
        confidence = float(np.max(probs))
        
        # Map string prediction back to Enum
        label = Label.from_string(str(pred))
        
        return Verdict(claim_id=claim.id, label=label, confidence=confidence, evidence=tuple(evidence))