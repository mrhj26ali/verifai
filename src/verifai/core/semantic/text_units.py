"""Token streams for embeddings: surface tokens, or Stanza lemmas (syntactic layer feeds semantics)."""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from verifai.core.lexical.lexicon import NEG_WORDS
from verifai.core.lexical.preprocessor import nltk_tokenize

STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEG_WORDS      # negations are never dropped


def _clean(tokens, drop_stopwords: bool) -> list:
    out = [t for t in tokens if any(ch.isalnum() for ch in t)]
    return [t for t in out if t not in STOPWORDS] if drop_stopwords else out


def surface_tokens(text: str, drop_stopwords: bool = False) -> list:
    return _clean([t.lower() for t in nltk_tokenize(text)], drop_stopwords)


def lemma_tokens(ann: dict, drop_stopwords: bool = False) -> list:
    toks = [str(w[1] or w[0]).lower() for sent in ann.get("sents", []) for w in sent if w[2] != "PUNCT"]
    return _clean(toks, drop_stopwords)


def claim_tokens(text: str, source: str = "surface", ann=None, drop_stopwords: bool = False) -> list:
    if source == "lemma" and ann is not None:
        return lemma_tokens(ann, drop_stopwords)
    return surface_tokens(text, drop_stopwords)


@dataclass
class TokenizedCorpus:
    doc_ids: list
    title: dict
    sents: dict

    def abstract_tokens(self, doc_id) -> list:
        return self.title[doc_id] + [t for s in self.sents[doc_id] for t in s]


def tokenize_corpus(corpus, source="surface", doc_ann=None, title_ann=None, drop_stopwords=False):
    ids = sorted(corpus)
    title, sents = {}, {}
    for d in ids:
        rec = corpus[d]
        if source == "lemma":
            anns = (doc_ann or {}).get(d)
            if anns is None or len(anns) != len(rec["sents"]) or d not in (title_ann or {}):
                raise RuntimeError(f"Missing/misaligned Stanza annotation for abstract {d}; "
                                   "use token_source: surface or restore the cache.")
            title[d] = lemma_tokens(title_ann[d], drop_stopwords)
            sents[d] = [lemma_tokens(a, drop_stopwords) for a in anns]
        else:
            title[d] = surface_tokens(rec["title"], drop_stopwords)
            sents[d] = [surface_tokens(s, drop_stopwords) for s in rec["sents"]]
    return TokenizedCorpus(ids, title, sents)