"""Lexical preprocessing: tokenization, stemming, recipe-based term extraction."""
from dataclasses import dataclass
from typing import Optional, Tuple
from functools import lru_cache
from nltk.stem import PorterStemmer
from nltk.tokenize import NLTKWordTokenizer

_TOKENIZER = NLTKWordTokenizer()
_STEMMER = PorterStemmer()

@lru_cache(maxsize=None)
def porter(word: str) -> str:
    return _STEMMER.stem(word)

def nltk_tokenize(text: str):
    return _TOKENIZER.tokenize(text)

@dataclass(frozen=True)
class Recipe:
    name: str
    source: str = "text"
    tokenizer: str = "nltk"
    lower: bool = True
    stem: Optional[str] = None
    bigrams: bool = False
    pos_keep: Optional[Tuple[str, ...]] = None
    drop_punct: bool = True
    entities: bool = False
    chunks: bool = False

def _text_tokens(text, r):
    toks = text.split() if r.tokenizer == "space" else nltk_tokenize(text)
    if r.lower:
        toks = [t.lower() for t in toks]
    if r.stem == "porter":
        toks = [porter(t) for t in toks]
    return toks

def unit_terms(r: Recipe, text: str):
    uni = _text_tokens(text, r)
    terms = list(uni)
    if r.bigrams:
        terms += [a + " " + b for a, b in zip(uni, uni[1:])]
    return terms

# Phase 1 recipes
RECIPES = {
    "p1_raw": Recipe("p1_raw", tokenizer="space", lower=False),
    "p1_tok": Recipe("p1_tok", lower=False),
    "p1_lower": Recipe("p1_lower"),
    "p1_stem": Recipe("p1_stem", stem="porter"),
    "p1_planned": Recipe("p1_planned", stem="porter", bigrams=True),
}