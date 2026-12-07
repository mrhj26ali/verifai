# Phase 3 design notes

## Ascending foundation
- Lexical (frozen): TF-IDF, abstracts `p1_stem`, sentences `p1_planned`, features `sim + neg_lex + dir_lex`, LR C=1.
- Syntactic: Stanza cache rebuilt by `scripts/build_stanza_cache.py` with the exact Phase 2 settings
  (general profile, tokenize_no_ssplit=True, identical file format). Lemmas + POS feed WordNet;
  dependency feature groups stay optional.
- Semantic (new): LSA, static vectors with pooling, WordNet/Lesk, fusion, NO INFO gate.
- Notebook 05 checks the foundation reproduces the Phase 2 dev numbers.

## Method choices and evidence
- BEIR (Thakur et al. 2021): BM25 is a strong zero-shot baseline; dense retrievers can underperform it.
  => semantic signals are fused with the lexical foundation (weights tuned by CV on train), never swapped in.
- SciVer shared task (Wadden & Lo 2021): most systems retrieve with TF-IDF/BM25; ParagraphJoint retrieves with
  BioSentVec cosine (a non-transformer sentence embedding) => pooled static embeddings are a legitimate retriever.
- QMUL-SDS: Enough-Info gate, then Support/Refute; trained on retrieved abstracts => `TwoStageLabeler`.
- Course scope (S06): WordNet + Lesk, TF-IDF, LSA, GloVe/word2vec/fastText, mean/IDF pooling, cosine.
- From memory (verify before citing): Deerwester 1990 (LSA), Lesk 1986, Pennington 2014 (GloVe),
  Bojanowski 2017 (fastText), Arora 2017 (SIF), Voorhees 1994 (WordNet expansion needs WSD).
- Out of scope: transformer encoders (SPECTER, BGE, BioBERT).

## Hypotheses (pre-registered)
H1 fusion > frozen lexical retriever (abstract MRR); H2 fusion > lexical sentence ranker;
H3 semantic features + gate raise Macro-F1(B); H4 domain/subword vectors beat GloVe on gene-heavy claims.

## Known caveat
Phase 1 labelled with `class_weight="balanced"`; Phase 2 (frozen) used none. The foundation keeps Phase 2's
setting; `balanced` is tested explicitly in notebook 04.

## Notebooks (thin drivers over src/verifai/experiments)
| # | File | Split | What it does |
|---|---|---|---|
| 01 | 01_semantic_resources | - | data/cache checks, vector coverage audit, WordNet/Lesk audit, LSA sanity |
| 02 | 02_retrieval_train | train | pooling scan, LSA k scan, component ranks (BM25 = reference row) |
| 03 | 03_fusion_train | train | CV-tuned z-score/RRF fusion search, pick fusion (keep only if CI > 0) |
| 04 | 04_labeling_freeze | train | forward feature selection, C, class_weight, two-stage gate; FREEZE config |
| 05 | 05_dev_evaluation | dev (once) | reproduction check, S0..S4 + R1 ladder, funnel, taxonomy, H1-H4 |