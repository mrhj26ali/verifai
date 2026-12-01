# Phase Doc — Required Sections

Path: `docs/phases/phase_NN_<slug>.md`. Pairs with `notebooks/phase_NN_<slug>.ipynb`.
Every section is mandatory. "N/A" with a reason is acceptable; silence is not.

1. **Title, phase ID, status, date**
2. **Objective** — research questions this phase answers
3. **Scope** — explicitly in / out
4. **Methodology & approach** — what was built and why this method
5. **Data & splits** — counts, label distribution, dataset version + SHA256
6. **Experimental protocol** — tuning budget, CV scheme, seeds, what was fitted where
7. **Metric definitions** — with `k`, formula reference, implementation path
8. **Results** — baseline / method / oracle ceiling, 95% CIs, fold std
9. **Error analysis** — failure patterns with concrete examples
10. **Limitations & threats to validity**
11. **Repository file map** — file → responsibility → its test file
12. **Reproduction** — exact command, config path, expected run directory
13. **Deviations from the draft notebook** — rule ID + rationale
14. **Handoff** — what the next phase inherits and must not redo

## File map format (section 11)
| File | Responsibility | Tests |
|---|---|---|
| `core/schemas.py` | Claim, Evidence, Verdict models | `tests/unit/test_schemas.py` |
| `retrievers/lexical.py` | BM25 adapter | `tests/unit/test_lexical.py` |
| `application/pipeline.py` | Retrieve → verify orchestration | `tests/unit/test_pipeline.py` |

## Results table format (section 8)
| System | Recall@5 (abstract) | Macro-F1 | 95% CI | Notes |
|---|---|---|---|---|
| Random retriever (baseline) | | | | |
| BM25 (this phase) | | | | dev-tuned |
| Oracle evidence (ceiling) | n/a | | | |