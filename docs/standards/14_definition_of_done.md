# Definition of Done — Phase Sign-Off

Target checklist. Tick what applies and record why the rest were skipped in the phase doc.

## Code
- [ ] Lint, type-check, and tests pass locally
- [ ] Every adapter has a unit test; every port has a contract test
- [ ] No hardcoded hyperparameters or paths in `src/`

## Experiment
- [ ] Split contract (EXP-01..03) audited and stated in the phase doc
- [ ] Corpus-vs-claims distinction stated (EXP-04)
- [ ] Baseline and oracle ceiling present (EXP-09)

## Reporting
- [ ] Headline is macro-F1 (verification) or Recall@k (retrieval), with 95% CI
- [ ] Oracle vs end-to-end gap reported (MET-06)
- [ ] Every number traceable to a committed config + commit hash

## Artifacts
- [ ] Notebook thin, runs clean top-to-bottom
- [ ] Phase doc complete per `13_phase_doc_template.md`
- [ ] Run directory contains config, manifest, metrics, predictions