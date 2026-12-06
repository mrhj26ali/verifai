"""Lexical retrieval: rank abstracts and sentences using TF-IDF or BM25."""
import numpy as np
from .encoder import RetrievalIndex
from .preprocessor import RECIPES, unit_terms

def rank_of(scores, cols):
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order))
    return int(pos[list(cols)].min()) + 1

def eval_abstracts(index, claims, q_terms, scorer="tfidf", k1=1.2, b=0.75):
    S = index.score_abstracts([q_terms[c["id"]] for c in claims], scorer, k1, b)
    ranks = {}
    for i, c in enumerate(claims):
        cols = [index.doc_pos[d] for d in c["gold_docs"] if d in index.doc_pos]
        if cols:
            ranks[c["id"]] = rank_of(S[i], cols)
    return S, ranks

def eval_sentences(index, claims, q_terms, scorer="tfidf", k1=1.2, b=0.75, target="first"):
    ranks = {}
    for c in claims:
        qt = q_terms[c["id"]]
        for doc_id, gold in c["evidence"].items():
            sents = index.sent_terms.get(doc_id)
            if not sents:
                continue
            g = [i for i in gold if i < len(sents)]
            if not g:
                continue
            sc = index.score_sentences(qt, doc_id, scorer, k1, b)
            cols = [min(g)] if target == "first" else g
            ranks[(c["id"], doc_id)] = rank_of(sc, cols)
    return ranks

def abstract_ranks(corpus, recipe_name, claims, scorer="tfidf", k1=1.2, b=0.75):
    r = RECIPES[recipe_name]
    doc_terms = {d: [unit_terms(r, text=s) for s in corpus[d]["sents"]] for d in corpus}
    titles = {d: unit_terms(r, text=corpus[d]["title"]) for d in corpus}
    index = RetrievalIndex(doc_terms, title_terms=titles)
    q = {c["id"]: unit_terms(r, text=c["claim"]) for c in claims}
    return eval_abstracts(index, claims, q, scorer, k1, b)[1]

def sentence_ranks(corpus, recipe_name, claims, scorer="tfidf", k1=1.2, b=0.75, target="first"):
    r = RECIPES[recipe_name]
    doc_terms = {d: [unit_terms(r, text=s) for s in corpus[d]["sents"]] for d in corpus}
    titles = {d: unit_terms(r, text=corpus[d]["title"]) for d in corpus}
    index = RetrievalIndex(doc_terms, title_terms=titles)
    q = {c["id"]: unit_terms(r, text=c["claim"]) for c in claims}
    return eval_sentences(index, claims, q, scorer, k1, b, target)