# TYPE — Typing & Domain Contracts

**TYPE-01 [CI] — `mypy --strict` passes on `src/`.** No untyped defs, no implicit `Any`.

**TYPE-02 [R] — Every domain object is a Pydantic model.**
`Claim`, `Evidence`, `Verdict`, `RetrievalResult`, `EvaluationReport`.
No bare dict crosses a layer boundary.

**TYPE-03 [R] — Domain models are immutable and closed.**
`model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)`
Immutability makes leakage harder to write: nothing silently mutates a split.

**TYPE-04 [R] — Labels are an `Enum`, not a string.**
`SUPPORT` / `CONTRADICT` / `NEI`. Dataset-native strings map to the enum in exactly
one place — the loader — and that mapping has a unit test.

**TYPE-05 [R] — Validate at the boundary, trust inside.**
Parse external data into domain models at the adapter edge. Core does not re-validate.

**TYPE-06 [R] — Accept abstract, return concrete.**
Signatures take `Sequence[Evidence]`; returns are `list[Evidence]`. Never mutable defaults.

**TYPE-07 [R] — Scores carry their meaning in the name.**
`relevance_score` (unbounded, BM25) is not `confidence` (0–1, calibrated). Never mix
them in one field. Document the range in the field description.

**TYPE-08 [R] — No `Any`, no bare `# type: ignore`.**
If you must silence mypy, name the code and the reason:
`# type: ignore[attr-defined]  # spacy stubs incomplete`

**TYPE-09 [R] — Three model families, kept separate.**
Domain models (`core/schemas.py`), config models (`core/config.py`), report/DTO models.
A config object is never passed where a domain object is expected.