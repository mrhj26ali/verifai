# DOC — Comments, Docstrings, Naming

> A comment explains **why**, never narrates **what**. If code needs a comment to say
> what it does, rename things or extract a function instead.

**DOC-01 [R] — No narration.**
```python
# BAD — narrating the obvious
# Loop over all the claims and compute the score for each claim
for claim in claims:
    score = scorer.score(claim)

# GOOD — the name says what; no comment needed
scores = [scorer.score(claim) for claim in claims]
```

**DOC-02 [R] — No monologues.** 1–2 lines max. A paragraph belongs in the phase doc or
an ADR — link to it.
```python
# BAD: BM25 (Best Matching 25) is a ranking function used by search engines to
# estimate relevance. It is based on the probabilistic retrieval framework developed
# in the 1970s and improves on TF-IDF by saturating term frequency and...

# GOOD: BM25 over TF-IDF: term saturation matters, claims repeat key terms. ADR-0003.
```

**DOC-03 [R] — Comments capture decisions, constraints, surprises.**
```python
# SciFact unlabelled claims are NEI, not negatives — dropping them inflates macro-F1.
# Corpus spans all splits by design (EXP-04); only claims are partitioned.
# k1=0.9 not the library default 1.5; tuned on train folds only (run 2026-11-14-a).
```

**DOC-04 [R] — No commented-out code, changelog comments, or author/date headers.**
Git is the history. Delete it.

**DOC-05 [R] — TODOs are actionable and owned.**
`# TODO(#42): swap for grouped CV once the verifier is supervised.`
Bare `# TODO: fix later` is banned.

**DOC-06 [R] — Docstrings on every public module, class, function.**
One-line summary; Args/Returns/Raises only when non-obvious. Types live in annotations.

**DOC-07 [R] — Names pronounceable and unabbreviated.**
`evidence_sentences` not `ev_sents`; `top_k` not `k`; booleans as predicates: `is_abstained`.

**DOC-08 [R] — No magic numbers, even commented ones.** Put it in config (CFG-01).