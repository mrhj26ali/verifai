# OPS — Errors, Logging, Performance

**OPS-01 [R]** — No bare `except`, no silent `except: pass`. Catch the narrowest exception; log with context; re-raise or translate.
**OPS-02 [R]** — Domain exceptions in `core/errors.py`. Adapters catch third-party exceptions and raise domain ones.
**OPS-03 [R]** — Fail fast on invalid config or missing data. Validate at startup.
**OPS-04 [R]** — `logging`, never `print`, inside `src/`. `print` allowed only in CLI via Typer/Rich.
**OPS-05 [R]** — Never log secrets, tokens, or raw licensed text at INFO.
**OPS-06 [R]** — Measure before optimizing. Profile, record the number, then change code.
**OPS-07 [R]** — Cache explicitly, keyed by content: `(dataset_version, split, config_hash)`.