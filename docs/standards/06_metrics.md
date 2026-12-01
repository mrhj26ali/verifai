# MET — Metrics & Reporting

**MET-01 [R] — Metrics live in `application/evaluation/`, never in a notebook.**
One implementation, imported everywhere. Prefer `sklearn` over hand-rolled formulas.

**MET-02 [R] — Accuracy is never the headline metric for verification.**
The 3-class distribution is imbalanced. Headline = **macro-F1**, always accompanied by
per-class precision/recall/F1 and a confusion matrix.

**MET-03 [R] — Right metric per stage.**

| Stage | Primary | Secondary |
|---|---|---|
| Abstract retrieval | Recall@k | Precision@k, MRR, nDCG@k |
| Sentence retrieval | Sentence Recall@k | Sentence F1 |
| Verification (oracle evidence) | Macro-F1 | Per-class F1, confusion matrix |
| End-to-end (retrieved evidence) | Macro-F1 | Abstention rate, coverage |
| Confidence quality | ECE | Brier score, reliability diagram |
| Serving (record from Phase 1) | p50 / p95 latency | Index size, claims/sec |

**MET-04 [R] — State `k` and the definition in every table header.**
"Recall@5 (abstract-level, any-gold-hit)" — not "Recall".

**MET-05 [R] — Report uncertainty.** Bootstrap 95% CI, ≥1000 resamples, on every headline
number. On a few-hundred-claim dev set the CI is points wide; a 1-point "gain" inside
that interval is noise and must be described as noise.

**MET-06 [R] — Separate retrieval failure from verification failure.**
Always show the oracle-evidence row beside the end-to-end row. The gap is the retrieval
bottleneck; without it you cannot know what to fix next phase.

**MET-07 [R] — Error analysis is a deliverable.**
≥10 sampled failures per class → `outputs/.../errors.jsonl`, plus a written pattern
summary. A number without error analysis is half a result.

**MET-08 [R] — Every number traceable to a run directory.**
If it cannot be regenerated from a committed config + commit hash, delete it.

**MET-09 [R] — Round consistently; never round before aggregating.** 3 decimals in tables.