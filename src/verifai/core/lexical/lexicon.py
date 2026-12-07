"""Shared lexical resources: negation words, direction cues (single source of truth)."""
from __future__ import annotations

from .preprocessor import porter

NEG_WORDS = frozenset({
    "no", "not", "nor", "n't", "never", "neither", "none", "cannot",
    "without", "nothing", "nobody",
})
IMPLICIT_NEG = frozenset({"fail", "lack", "absent", "absence", "unable", "insufficient"})
IMPLICIT_STEMS = frozenset(porter(w) for w in IMPLICIT_NEG)

_UP = ("increase increased increases increasing rise rises rose risen rising elevate elevated "
       "elevates enhance enhanced enhances raise raised raises high higher greater more promote "
       "promotes promoted induce induces induced stimulate stimulates stimulated activate "
       "activates activated upregulate upregulated upregulation improve improved improves boost "
       "boosted expand expanded accelerate accelerated amplify amplified gain gains grow growth "
       "overexpress overexpressed overexpression").split()
_DOWN = ("decrease decreased decreases decreasing reduce reduced reduces reducing reduction lower "
         "lowered lowers low decline declined declines impair impaired impairs block blocked blocks "
         "diminish diminished less fewer few downregulate downregulated downregulation deplete "
         "depleted depletion prevent prevents prevented attenuate attenuated abolish abolished loss "
         "lost delay delayed slow slowed limit limited").split()

DIR_LEX = {w: 1 for w in _UP}
DIR_LEX.update({w: -1 for w in _DOWN})
DIR_STEM: dict = {}
for _w, _d in DIR_LEX.items():
    DIR_STEM.setdefault(porter(_w), _d)

GENERIC = frozenset({"level", "rate", "effect", "risk", "amount", "number", "change", "patient",
                     "study", "group", "use", "case", "increase", "decrease", "be", "have", "do"})


def clip(x, lim: int = 2) -> float:
    return float(max(-lim, min(lim, x)))


def direction_of(text, lemma=None) -> int:
    """+1 / -1 / 0 for increase-like / decrease-like / neither."""
    low = str(text).lower()
    lem = str(lemma or "").lower()
    if lem in DIR_LEX:
        return DIR_LEX[lem]
    if low in DIR_LEX:
        return DIR_LEX[low]
    return DIR_STEM.get(porter(low), 0)