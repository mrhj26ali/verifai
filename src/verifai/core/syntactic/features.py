"""Syntactic feature extractors for claim verification.

Phase 2 found these features did NOT improve over lexical baseline, but they remain
a reusable toolkit for Phase 3 experiments (e.g., alongside semantic cosine features).

Feature groups:
- neg_dep: negation attached to a head, claim/evidence head mismatches
- svo: subject-verb-object with passives normalised, negation conflicts, role swaps
- ent: shared named entities
- dir_dep: direction cues linked through the parse, with negation flipping the sign
"""
from collections import defaultdict
from functools import lru_cache
from typing import List, Set, Tuple

from nltk.stem import PorterStemmer

_STEMMER = PorterStemmer()


@lru_cache(maxsize=None)
def porter(word: str) -> str:
    return _STEMMER.stem(word)


# --------------------------------------------------------------------------- constants
# Word indices in a stored word: [text, lemma, upos, xpos, head, deprel, feats]
_T, _LM, _U, _X, _H, _D, _F = range(7)

CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "ADJ"}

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
DIR_STEM = {}
for _w, _d in DIR_LEX.items():
    DIR_STEM.setdefault(porter(_w), _d)

# words too generic to count as "the thing a direction cue is about"
GENERIC = frozenset({"level", "rate", "effect", "risk", "amount", "number", "change", "patient",
                     "study", "group", "use", "case", "increase", "decrease", "be", "have", "do"})

FEATURE_GROUPS = {
    "neg_dep": ["nd_neg_claim", "nd_neg_ev", "nd_head_mismatch", "nd_head_shared", "nd_xor"],
    "svo": ["sv_verb_match", "sv_subj_match", "sv_obj_match", "sv_full_match",
            "sv_neg_conflict", "sv_role_swap", "sv_n_claim"],
    "ent": ["en_shared", "en_tok_cov", "en_claim"],
    "dir_dep": ["dd_claim", "dd_ev", "dd_conflict_any", "dd_conflict_linked", "dd_agree_linked"],
}
SYNTACTIC_GROUPS = ("neg_dep", "svo", "ent", "dir_dep")


# --------------------------------------------------------------------------- helpers
def is_negation_word(w) -> bool:
    """Check if a stored word [text, lemma, upos, xpos, head, deprel, feats] is a negation."""
    low = str(w[0]).lower()
    lem = str(w[1] or "").lower()
    return low in NEG_WORDS or lem in NEG_WORDS or "Polarity=Neg" in (w[6] or "")


def direction_of(text, lemma=None) -> int:
    """Return +1 / -1 / 0 for increase-like / decrease-like / neither."""
    low = str(text).lower()
    lem = str(lemma or "").lower()
    if lem in DIR_LEX:
        return DIR_LEX[lem]
    if low in DIR_LEX:
        return DIR_LEX[low]
    return DIR_STEM.get(porter(low), 0)


def _clip(x, lim=2) -> float:
    return float(max(-lim, min(lim, x)))


def all_sents(anns: List[dict]) -> List[list]:
    """Flatten all sentences from a list of annotations."""
    return [s for a in anns for s in a.get("sents", [])]


def children_map(sent: list) -> dict:
    """Build a children map: head_index -> [child_indices]."""
    ch = defaultdict(list)
    for i, w in enumerate(sent):
        h = int(w[_H]) - 1
        if h >= 0:
            ch[h].append(i)
    return ch


def _lem(sent: list, idx) -> str:
    if idx is None:
        return ""
    w = sent[idx]
    return str(w[_LM] or w[_T]).lower()


def content_lemmas(anns: List[dict]) -> Set[str]:
    """Extract content-word lemmas from annotations."""
    return {_lem(s, i) for s in all_sents(anns) for i, w in enumerate(s) if w[_U] in CONTENT_UPOS}


def verb_lemmas(anns: List[dict]) -> Set[str]:
    """Extract verb lemmas from annotations."""
    return {_lem(s, i) for s in all_sents(anns) for i, w in enumerate(s) if w[_U] == "VERB"}


# --------------------------------------------------------------------------- neg_dep features
def negated_heads(anns: List[dict]) -> Tuple[Set[str], int]:
    """Return (set of lemmas that carry a negation, number of negation cues)."""
    heads, count = set(), 0
    for sent in all_sents(anns):
        for i, w in enumerate(sent):
            if is_negation_word(w):
                count += 1
                h = int(w[_H]) - 1
                if h >= 0:
                    heads.add(_lem(sent, h))
    return heads, count


def neg_dep_features(c_anns: List[dict], e_anns: List[dict]) -> dict:
    """Negation dependency features: negated heads, mismatches, XOR."""
    hc, nc = negated_heads(c_anns)
    he, ne = negated_heads(e_anns)
    lc, le = content_lemmas(c_anns), content_lemmas(e_anns)
    mismatch = len((hc & le) - he) + len((he & lc) - hc)
    return {
        "nd_neg_claim": float(min(nc, 3)),
        "nd_neg_ev": float(min(ne, 3)),
        "nd_head_mismatch": float(min(mismatch, 3)),
        "nd_head_shared": float(bool(hc & he)),
        "nd_xor": float((nc > 0) != (ne > 0)),
    }


# --------------------------------------------------------------------------- SVO features
def svo_tuples(anns: List[dict]) -> List[Tuple[str, str, str, bool]]:
    """Extract (subject lemma, verb lemma, object lemma, negated) for every VERB.
    Passives are normalised (nsubj:pass -> object, obl:agent -> subject)."""
    out = []
    for sent in all_sents(anns):
        ch = children_map(sent)
        for i, w in enumerate(sent):
            if w[_U] != "VERB":
                continue
            subs, objs, neg = [], [], False
            for c in ch.get(i, []):
                dep = sent[c][_D]
                if dep in ("nsubj", "csubj", "obl:agent"):
                    subs.append(c)
                elif dep in ("obj", "iobj", "nsubj:pass", "csubj:pass"):
                    objs.append(c)
                if is_negation_word(sent[c]):
                    neg = True
            if not subs and not objs:
                continue
            verb = _lem(sent, i)
            for s in (subs or [None]):
                for o in (objs or [None]):
                    out.append((_lem(sent, s), verb, _lem(sent, o), neg))
    return out


def svo_features(c_anns: List[dict], e_anns: List[dict]) -> dict:
    """SVO alignment features: verb/subject/object match, negation conflicts, role swaps."""
    feats = {k: 0.0 for k in FEATURE_GROUPS["svo"]}
    ct, et = svo_tuples(c_anns), svo_tuples(e_anns)
    feats["sv_n_claim"] = float(min(len(ct), 3))
    if not ct:
        return feats
    e_lemmas = content_lemmas(e_anns)
    e_verbs = {t[1] for t in et} | verb_lemmas(e_anns)
    feats["sv_verb_match"] = sum(t[1] in e_verbs for t in ct) / len(ct)
    feats["sv_subj_match"] = float(any(t[0] and t[0] in e_lemmas for t in ct))
    feats["sv_obj_match"] = float(any(t[2] and t[2] in e_lemmas for t in ct))
    full = conflict = swap = False
    for a in ct:
        for b in et:
            if a[1] == b[1]:
                if (a[0] and a[0] == b[0]) or (a[2] and a[2] == b[2]):
                    full = True
                if a[3] != b[3]:
                    conflict = True
            if a[0] and a[2] and a[0] == b[2] and a[2] == b[0]:
                swap = True
    feats["sv_full_match"] = float(full)
    feats["sv_neg_conflict"] = float(conflict)
    feats["sv_role_swap"] = float(swap)
    return feats


# --------------------------------------------------------------------------- entity features
def ent_features(c_ann: dict, e_anns: List[dict]) -> dict:
    """Named entity overlap features."""
    ce = {str(e[0]).lower() for e in c_ann.get("ents", [])}
    ee = {str(e[0]).lower() for a in e_anns for e in a.get("ents", [])}
    c_tok = {t for e in ce for t in e.split()}
    e_tok = {t for e in ee for t in e.split()}
    return {
        "en_shared": float(min(len(ce & ee), 3)),
        "en_tok_cov": (len(c_tok & e_tok) / len(c_tok)) if c_tok else 0.0,
        "en_claim": float(min(len(ce), 4)),
    }


# --------------------------------------------------------------------------- direction features
def direction_cues(anns: List[dict]) -> List[Tuple[int, Set[str]]]:
    """Extract (signed direction, set of nearby content lemmas) for every direction cue.
    The sign is flipped when the cue is negated or sits under an implicit negator."""
    cues = []
    for sent in all_sents(anns):
        ch = children_map(sent)
        adj = defaultdict(set)
        for i, w in enumerate(sent):
            h = int(w[_H]) - 1
            if h >= 0:
                adj[i].add(h)
                adj[h].add(i)
        for i, w in enumerate(sent):
            d = direction_of(w[_T], w[_LM])
            if d == 0:
                continue
            flip = any(is_negation_word(sent[c]) for c in ch.get(i, []))
            h = int(w[_H]) - 1
            if h >= 0:
                if any(is_negation_word(sent[c]) for c in ch.get(h, []) if c != i):
                    flip = True
                if _lem(sent, h) in IMPLICIT_NEG:
                    flip = True
            seen, frontier = {i}, {i}
            for _ in range(2):
                frontier = {n for f in frontier for n in adj[f]} - seen
                seen |= frontier
            neigh = {_lem(sent, j) for j in seen if j != i and sent[j][_U] in CONTENT_UPOS}
            neigh = {t for t in neigh if t not in GENERIC and t not in DIR_LEX}
            cues.append((-d if flip else d, neigh))
    return cues


def dir_dep_features(c_anns: List[dict], e_anns: List[dict]) -> dict:
    """Direction dependency features: conflict/agree with linked content lemmas."""
    cc, ec = direction_cues(c_anns), direction_cues(e_anns)
    conflict_any = conflict_linked = agree_linked = 0.0
    for dc, nc in cc:
        for de, ne in ec:
            linked = bool(nc & ne)
            if dc * de < 0:
                conflict_any = 1.0
                if linked:
                    conflict_linked = 1.0
            elif dc * de > 0 and linked:
                agree_linked = 1.0
    return {
        "dd_claim": _clip(sum(d for d, _ in cc)),
        "dd_ev": _clip(sum(d for d, _ in ec)),
        "dd_conflict_any": conflict_any,
        "dd_conflict_linked": conflict_linked,
        "dd_agree_linked": agree_linked,
    }