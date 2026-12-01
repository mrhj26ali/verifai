# CFG — Configuration & Reproducibility

**CFG-01 [R] — Zero magic values in Python.**
Paths, `top_k`, `k1`, `b`, seeds, model names, folds, thresholds → `configs/*.yaml`.
A literal number in a `.py` file is acceptable only if it is a mathematical constant.

**CFG-02 [R] — Configs are validated by a schema.**
Hydra + Pydantic structured configs. A typo'd key fails at startup, not mid-run.

**CFG-03 [R] — No absolute or user-specific paths.**
Use `${oc.env:...}` or project-relative paths.

**CFG-04 [R] — One experiment = one config = one output directory.**
`outputs/<phase>/<run_id>/` holds `config.yaml`, `manifest.json`, `metrics.json`,
`predictions.jsonl`, figures. Nothing overwrites a previous run.

**CFG-05 [R] — Every run writes a manifest.** This is what makes a number defensible.

**CFG-06 [R] — Seeds are set centrally, once.**
One `set_seed(seed)` in `infrastructure/`, called by the entrypoint. Covers `random`,
`numpy`, and from Phase 4 `torch`. Adapters never seed themselves.

**CFG-07 [R] — Pin dependencies.** Ranges in `pyproject.toml`, exact versions in the
lockfile, lockfile committed. "Works on my machine" is not a result.

## Manifest shape
```json
{
  "git_commit": "a1b2c3d",
  "git_dirty": false,
  "dataset_version": "scifact-1.0",
  "dataset_sha256": "...",
  "split_sizes": {"train": 0, "dev": 0},
  "label_distribution": {"train": {}, "dev": {}},
  "seed": 1337,
  "config_hash": "...",
  "package_versions": {"scikit-learn": "...", "pydantic": "..."},
  "duration_s": 0.0
}
```