# VerifAI Engineering Standards

**Status:** Active · **Scope:** all code, configs, notebooks, docs in `verifai/`

## Precedence
1. `CONTEXT.md` — what the project is (identity, architecture, current phase).
2. These standards — how we build it.
3. `docs/adr/NNNN-*.md` — may override a rule, with written rationale only.

## How to use
Every rule has an ID. Cite it in review instead of arguing taste:
> Blocking: violates EXP-02 — vectorizer fitted on train+dev.

`[CI]` = machine-enforced. `[R]` = human review.
A rule that is neither enforced nor checked is a wish, not a rule.

## Index
| File | Prefix | Covers |
|---|---|---|
| 01_architecture.md | ARCH | Dependency rule, ports, DI, composition root |
| 02_typing_and_contracts.md | TYPE | Pydantic models, mypy, enums |
| 03_configuration.md | CFG | Hydra, manifests, seeds, pinning |
| 04_splits_and_leakage.md | EXP-01..06 | Train/dev/test contract, leakage |
| 05_validation_protocol.md | EXP-07..11 | CV, seeds, baselines, comparisons |
| 06_metrics.md | MET | Metric choice, CIs, error analysis |
| 07_testing.md | TST | Unit, contract, golden tests |
| 08_comments_and_naming.md | DOC | Why-not-what comments, docstrings |
| 09_notebooks.md | NB | Thin notebook rules |
| 10_operations.md | OPS | Errors, logging, performance |
| 11_git_and_ci.md | GIT | Commits, PRs, pre-commit, CI gates |
| 12_notebook_translation.md | PORT | Draft notebook → repo checklist |
| 13_phase_doc_template.md | — | Required phase doc sections |
| 14_definition_of_done.md | — | Phase sign-off gate |

## Priority
`04` and `05` outrank everything. Clean architecture producing a contaminated
number is worth less than a messy script producing an honest one.