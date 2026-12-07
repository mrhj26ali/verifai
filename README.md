# VerifAI - scientific claim verification on SciFact

Pipeline: **abstract retrieval -> sentence ranking -> label (SUPPORT / CONTRADICT / NO INFO)**, built in
ascending layers: lexical (Phase 1) -> syntactic (Phase 2) -> semantic (Phase 3).

| Phase | Layer | Outcome |
|---|---|---|
| 1 | Lexical TF-IDF, preparation recipes, explainable label features | Baseline, retrieval is the main error source |
| 2 | Syntax (Stanza lemmas/POS/dependencies) | No significant gain; frozen pipeline stays lexical |
| 3 | Semantics: LSA, WordNet/Lesk, static vectors, fusion, NO INFO gate | See `reports/phase3_semantic/` |

BM25 is an **external reference baseline** (`configs/baselines/bm25_reference.yaml`), not a phase finding.

## Layout

    configs/           data, phase configs (frozen choices), BM25 reference
    scripts/           download_data, download_resources, build_stanza_cache
    src/verifai/
      data.py          SciFact loading
      core/lexical/    recipes, TF-IDF/BM25 index, lexical features (Phase 1)
      core/syntactic/  Stanza cache + dependency feature groups (Phase 2)
      core/semantic/   LSA, vectors, pooling, dense space, WordNet, fusion (Phase 3)
      pipeline/        resources, scorers, feature builder, verifier, labelers
      evaluation/      ranks, bootstrap comparisons, label metrics, taxonomy
      experiments/     train-side selection + one-shot dev evaluation
      reporting/       tables / figures / json writer
    notebooks/         thin Phase 3 notebooks (run in order 01 -> 05)
    docs/              design notes

## Run

    python -m venv .venv; .\.venv\Scripts\Activate.ps1
    pip install -e ".[notebooks,stanza]"
    python scripts/download_data.py
    python scripts/download_resources.py
    python scripts/build_stanza_cache.py     # rebuilds the Phase 2 cache (~1 h, resumable)
    python _nb/convert.py _nb notebooks
    jupyter lab notebooks/

The Stanza cache lives in `data/scifact/stanza_cache/` (`claims.jsonl`, `docs.jsonl`,
`titles.jsonl`). It is rebuilt with the exact Phase 2 settings, so annotations are identical.

## Protocol

Selection happens on **train** only (5-fold CV, paired-bootstrap verdicts). Notebook 04 freezes the
configuration; notebook 05 scores **dev once** with it. Test labels are hidden and never used.