"""WordNet tools: simplified Lesk WSD (ties/no overlap = no decision), synonym expansion, antonyms.

Consumes the syntactic layer: lemmas + POS come from the Stanza cache.
"""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.corpus import wordnet as wn

from .text_units import STOPWORDS

WN_POS = {"NOUN": "n", "PROPN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}


def ensure_wordnet() -> None:
    try:
        wn.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError("WordNet is missing: run `python scripts/download_resources.py`") from exc


def tagged_lemmas(anns) -> list:
    """[(lemma, wn_pos)] content words from stored Stanza annotations."""
    out = []
    for ann in anns:
        for sent in ann.get("sents", []):
            for w in sent:
                pos = WN_POS.get(w[2])
                lem = str(w[1] or w[0]).lower()
                if pos and lem.isalpha() and len(lem) > 2 and lem not in STOPWORDS:
                    out.append((lem, pos))
    return out


@lru_cache(maxsize=None)
def _signature(synset_name: str) -> frozenset:
    s = wn.synset(synset_name)
    text = " ".join([s.definition()] + list(s.examples()))
    words = (w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOPWORDS)
    return frozenset(wn.morphy(w) or w for w in words)


@lru_cache(maxsize=None)
def _senses(lemma: str, pos: str, limit: int) -> tuple:
    return tuple(wn.synsets(lemma, pos=pos)[:limit])


@lru_cache(maxsize=None)
def antonym_set(lemma: str, pos: str, limit: int) -> frozenset:
    names = set()
    for s in _senses(lemma, pos, limit):
        for l in s.lemmas():
            if l.name().lower() == lemma:
                names.update(a.name().lower() for a in l.antonyms())
    return frozenset(names)


@lru_cache(maxsize=None)
def synonym_set(lemma: str, pos: str, limit: int) -> frozenset:
    names = set()
    for s in _senses(lemma, pos, limit):
        names.update(n.lower() for n in s.lemma_names() if "_" not in n)
    names.discard(lemma)
    return frozenset(names)


class WordNetTools:
    def __init__(self, max_senses: int = 3, min_overlap: int = 1, max_synonyms: int = 3):
        ensure_wordnet()
        self.max_senses, self.min_overlap, self.max_synonyms = max_senses, min_overlap, max_synonyms

    def disambiguate(self, lemma: str, pos: str, context) -> tuple:
        """(synset | None, reason). Monosemous words need no WSD; Lesk ties give no decision."""
        senses = wn.synsets(lemma, pos=pos)
        if not senses:
            return None, "unknown"
        if len(senses) == 1:
            return senses[0], "monosemous"
        scored = [(len(_signature(s.name()) & context), s) for s in senses]
        best = max(sc for sc, _ in scored)
        winners = [s for sc, s in scored if sc == best]
        if best < self.min_overlap:
            return None, "no_overlap"
        if len(winners) > 1:
            return None, "tie"
        return winners[0], "lesk"

    def expand(self, tagged) -> list:
        """Synonyms of the disambiguated senses of the claim's content words (single words only)."""
        words = {l for l, _ in tagged}
        out = []
        for lemma, pos in dict.fromkeys(tagged):
            syn, _ = self.disambiguate(lemma, pos, frozenset(words - {lemma}))
            if syn is None:
                continue
            added = 0
            for name in syn.lemma_names():
                name = name.lower()
                if "_" in name or name == lemma or name in words or name in out:
                    continue
                out.append(name)
                added += 1
                if added >= self.max_synonyms:
                    break
        return out

    def pair_features(self, claim_tagged, ev_tagged) -> dict:
        c_set, e_set = {l for l, _ in claim_tagged}, {l for l, _ in ev_tagged}
        ms = self.max_senses
        ant = sum(1 for l, p in set(claim_tagged) if antonym_set(l, p, ms) & e_set)
        ant += sum(1 for l, p in set(ev_tagged) if antonym_set(l, p, ms) & c_set)
        syn = sum(1 for l, p in set(claim_tagged) if l not in e_set and synonym_set(l, p, ms) & e_set)
        known = sum(1 for l, p in set(claim_tagged) if _senses(l, p, 1))
        n = max(1, len(c_set))
        return {"wn_antonym_hits": float(min(ant, 3)), "wn_antonym_any": float(ant > 0),
                "wn_syn_overlap": syn / n, "wn_cov": known / n}