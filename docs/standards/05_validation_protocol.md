# EXP-07..11 — Validation Protocol

**EXP-07 [R] — Small train set ⇒ cross-validation is mandatory for tuning.**
SciFact train is small enough that single-split variance can exceed the gap between
two methods. Use stratified k-fold (k=5) over **claims**, grouped by source document
when fitting a supervised verifier. Report **mean ± std across folds**, then refit on
full train. Use nested CV if you need an unbiased estimate with no labelled test set.

**EXP-08 [R] — Multiple seeds for anything stochastic.**
≥3 seeds; report mean ± std. A single-seed result is a demo, not a measurement.

**EXP-09 [R] — Baselines and ceilings are not optional.** Every phase reports:
- (a) trivial baseline — majority-class verifier / random retriever
- (b) the phase's method
- (c) oracle ceiling — verifier given gold evidence

Without (a) and (c) a score has no interpretation.

**EXP-10 [R] — Freeze the comparison protocol across phases.**
Same splits, same `k`, same metric code, same preprocessing for anything compared to a
previous phase. If the protocol changes, re-run the old phase or mark it incomparable.

**EXP-11 [R] — Negative results are results.**
If the syntactic phase does not beat the lexical phase, report it. Do not tune until it does.

## SciFact protocol (proposed — confirm against the loader, not memory)
Test labels are withheld for the leaderboard, so dev may be the only labelled
evaluation set. If confirmed:
1. All tuning via 5-fold CV on **train**.
2. Dev touched **once per phase**, for the reported number.
3. Every dev number labelled `dev-tuned`; no claim of a held-out estimate.
4. Record actual split sizes and label distributions programmatically at load time.