# GIT — Commits, Review, CI

**GIT-01 [R] — Conventional commits.**
`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`. Scope encouraged:
`feat(retrievers): add BM25 adapter`.

**GIT-02 [R] — One concern per PR.** Small enough to review in 15 minutes.

**GIT-03 [CI] — No data, models, or outputs in Git.**
`datasets/`, `outputs/`, `*.ckpt` ignored. Track data by version + SHA256 in the manifest.

**GIT-04 [R] — Any deviation from these standards needs an ADR.**
`docs/adr/NNNN-short-title.md`: Context → Decision → Consequences → Alternatives rejected.

**GIT-05 [CI] — Pre-commit chain.**
`ruff check` + `ruff format` → `mypy --strict` → `import-linter` → `nbstripout` →
`detect-secrets` → `check-yaml` → `end-of-file-fixer`.

**GIT-06 [CI] — CI gates on every PR.**
lint → type → import contracts → unit tests → notebook smoke-run.
Integration job runs nightly or on label.

**GIT-07 [R] — Review comments cite rule IDs.**
"Violates EXP-03" is reviewable. "This feels wrong" is not.

**GIT-08 [R] — Branch naming.** `feat/phase01-lexical-retriever`, `fix/scifact-label-map`.