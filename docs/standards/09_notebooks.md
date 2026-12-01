# NB — Notebooks

**NB-01 [R] — 80% markdown and charts, 20% code.** Notebooks argue a case; `src/` works.

**NB-02 [CI] — Zero business logic in a notebook.**
No function defs beyond plotting helpers, no classes, no metric formulas, no
preprocessing. If a cell is reusable it moves to `src/` and gets a test.

**NB-03 [R] — Notebooks call the application layer, not adapters.**
Load config → call the experiment runner → render the report. Wiring adapters by hand
in a cell bypasses the composition root and hides the real dependency graph.

**NB-04 [CI] — No `!pip install`, no `sys.path` hacks, no `os.chdir`.**
Package installed with `pip install -e .`. Absolute imports: `from verifai...`.

**NB-05 [CI] — `nbstripout` in pre-commit.** Outputs are artifacts; they live in `outputs/`.

**NB-06 [R] — Runs top-to-bottom on a clean kernel before commit.** No hidden state.

**NB-07 [R] — Every notebook pairs with a phase doc of the same slug.**
`notebooks/phase_01_lexical_baseline.ipynb` ↔ `docs/phases/phase_01_lexical_baseline.md`.

**NB-08 [R] — Fixed structure.**
Question → setup → method → results → error analysis → limitations → next phase.
A notebook without a limitations section is marketing.

**NB-09 [R] — Figures are generated, not pasted.**
Every chart comes from a call into `application/` or a plotting helper, is saved to the
run directory, and is referenced by path. No screenshots.