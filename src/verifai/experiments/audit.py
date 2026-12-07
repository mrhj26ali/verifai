"""Semantic resource audits: vector coverage (H4 groundwork) and WordNet/Lesk success & failure cases."""
from __future__ import annotations

import pandas as pd

from verifai.core.semantic.coverage import coverage_report
from verifai.core.semantic.text_units import claim_tokens
from verifai.core.semantic.wordnet import tagged_lemmas


def coverage_tables(res) -> pd.DataFrame:
    claims = res.splits["train"] + res.splits["dev"]
    rows = []
    for name in res.enabled_models():
        wv = res.vectors(name)
        for src in ["surface"] + (["lemma"] if res.has_ann else []):
            tc = res.tokenized(src, False)
            corpus_tokens = [[t for d in tc.doc_ids for t in tc.abstract_tokens(d)]]
            claim_toks = [claim_tokens(c["claim"], src, res.claim_ann.get(c["id"])) for c in claims]
            for scope, lists in (("abstracts", corpus_tokens), ("claims", claim_toks)):
                rows.append({"model": name, "tokens": src, "scope": scope, **coverage_report(lists, wv)})
    return pd.DataFrame(rows).set_index(["model", "tokens", "scope"])


def wordnet_cases(res, claims, n: int = 10) -> pd.DataFrame:
    """Per content word of the first claims: decision reason and chosen definition (inspect successes/failures)."""
    tools = res.wordnet()
    if tools is None:
        raise RuntimeError("WordNet audit needs the Stanza cache and wordnet.enabled: true")
    rows = []
    for c in claims[:n]:
        tagged = tagged_lemmas([res.claim_ann[c["id"]]])
        words = {l for l, _ in tagged}
        for lemma, pos in dict.fromkeys(tagged):
            syn, reason = tools.disambiguate(lemma, pos, frozenset(words - {lemma}))
            rows.append({"claim": c["claim"][:80], "word": lemma, "pos": pos, "decision": reason,
                         "synset": syn.name() if syn else None,
                         "definition": syn.definition()[:80] if syn else None})
    return pd.DataFrame(rows)