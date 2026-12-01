# Datasets

Raw data is **never committed** (see `.gitignore`). This file records provenance and licensing.

## SciFact (Phases 1–3)

| Field | Value |
|---|---|
| Source | https://github.com/allenai/scifact |
| License | **CC BY-NC 2.0 — NonCommercial** |
| Code license (upstream repo) | Apache-2.0 (data is *not* covered by this) |
| Local path | `datasets/scifact/` |
| Version / SHA256 | recorded per run in `outputs/<run_id>/manifest.json` |

**Citation**
> Wadden et al. *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020.

## Usage terms

CC BY-NC 2.0 permits non-commercial research and redistribution with attribution.
Accordingly:

- Academic benchmarking, coursework, and publication: **permitted**.
- Bundling SciFact-derived artifacts (fine-tuned weights, indexes, caches) into a
  commercial product: **not permitted** without separate rights from AllenAI.

Any future commercial deployment must use a commercially-licensed data source.
This constraint is tracked before the Global Verifier phase, not after.