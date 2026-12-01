# PORT — Draft Notebook → Repo Translation

Run this for every draft notebook. **Order matters: audit before porting.**

**PORT-01 — Inventory.** Tag every cell: `config` / `domain` / `adapter` /
`orchestration` / `metric` / `narrative` / `plot`. Untagged cells are dead code — delete.

**PORT-02 — Audit first.** Check the draft against EXP-01..11 and MET-01..09. Write the
full violation list *before* writing any new code.

**PORT-03 — Extract config.** Every literal → `configs/phase_NN/*.yaml`.

**PORT-04 — Extract domain.** Dicts and tuples → Pydantic models in `core/schemas.py`.

**PORT-05 — Extract adapters.** Retrieval/verification → `retrievers/`, `verifiers/`,
each with a unit test and covered by the port contract test.

**PORT-06 — Extract orchestration.** → `application/pipeline.py`, constructor-injected.

**PORT-07 — Extract metrics.** → `application/evaluation/`, with golden tests.

**PORT-08 — Fix the flaws.** Record each fix in the phase doc under
*Deviations from draft*, with the rule ID it violated and the reason.

**PORT-09 — Rebuild the notebook thin** (NB-01..09).

**PORT-10 — Re-run and reconcile.** Compare new numbers to the draft's.
**Every difference must be explained** — bug fixed, leak removed, metric redefined.
An unexplained delta blocks sign-off.

**PORT-11 — Write the phase doc** per `13_phase_doc_template.md`, including the file map.

## Audit output format
| Cell | Tag | Violation | Rule | Fix |
|---|---|---|---|---|
| 12 | adapter | `TfidfVectorizer().fit_transform(all_claims)` | EXP-03 | fit on train only |