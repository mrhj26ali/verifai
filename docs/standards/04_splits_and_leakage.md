# EXP-01..06 — Splits & Leakage

> Outranks every other standard. A contaminated number cannot be rescued by clean code.

**EXP-01 [R] — Three splits, three jobs. No exceptions.**

| Split | Permitted | Forbidden |
|---|---|---|
| `train` | Fit parameters, CV, hyperparameter search | Reporting as a result |
| `dev` | Model selection, tuning, early stopping | Fitting; claiming an unbiased estimate |
| `test` | One final evaluation at sign-off | Tuning, iterating, "just checking" |

**EXP-02 [R] — Never concatenate train + dev for fitting.**
Not for the vectorizer, not for IDF, not for "we need more data". If you refit on
train+dev for a final model, you may evaluate only on `test`, and the doc must say so.

**EXP-03 [R] — Anything fitted is fitted on train only.**
Vocabulary, IDF, scalers, thresholds, calibration maps, class weights. Persist the
fitted object. `.fit()` on train, `.transform()` on dev/test. A single
`.fit_transform()` over all data is a defect, not a shortcut.

**EXP-04 [R] — The corpus is not the claims.**
The SciFact abstract corpus is the retrieval index and is legitimately shared across
splits — that is the task, not leakage. **Claims** are what must be partitioned.
Never split documents. State this in the phase doc so reviewers don't misread it.

**EXP-05 [R] — Check duplicate / near-duplicate claims across splits.**
Run the check in the loader, log collisions, record the count. Report it even if zero.

**EXP-06 [R] — Declare a tuning budget; log every dev evaluation.**
Each config tried against dev burns degrees of freedom. Record the count in the phase
doc ("36 configs evaluated on dev"). If dev is the only labelled set available, every
number is labelled **`dev-tuned`**, never **`held-out`**.