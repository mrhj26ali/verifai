# Phase 3: Semantic Retrieval — Design

## Scope (from lectures weeks 6–8 + lab)
- **LSA** (Latent Semantic Analysis) on frozen TF-IDF matrix
- **Static embeddings** (GloVe / FastText / in-domain word2vec) with mean pooling
- **Hybrid retrieval**: BM25 ⊕ dense fusion
- **NO INFO calibration**: similarity threshold / three-way classifier
- **Stage-3 semantic features**: cosine similarity + frozen lexical features

## Pre-registered Hypotheses
- **H1**: LSA(k) or dense improves abstract MRR over frozen BM25 (0.807), or hybrid does
- **H2**: Dense sentence vectors improve sentence MRR over 0.700
- **H3**: Semantic similarity features + NO INFO gate raise Macro-F1(B) over 0.520 and NO INFO F1 over ~0.50
- **H4**: Subword/domain vectors beat GloVe on gene-heavy claims (coverage audit)

## Protocol
- All design choices on **train** (809 claims)
- **Freeze** → dev once (300 claims)
- Same harness: paired bootstrap, funnel, error taxonomy
- Frozen baseline: Phase 2 BM25 (dev MRR 0.807, Macro-F1 0.447)

## Implementation Plan
1. LSA: `TruncatedSVD` on frozen TF-IDF matrix, fit once at k=500, evaluate k∈{100,200,300,500}
2. Static embeddings: GloVe (`glove-wiki-gigaword-100`), FastText (in-domain trained), mean pooling
3. Hybrid: score/rank fusion of BM25 + dense, tuned on train
4. NO INFO gate: calibrated threshold on similarity scores
5. Stage-3 features: cosine similarity + frozen `[sim, neg_lex, dir_lex]`

## Repo Structure
```text
src/verifai/core/semantic/
├── __init__.py         # Package initialization
├── lsa.py              # LSA on TF-IDF
├── embeddings.py       # Static embeddings (GloVe, FastText)
├── pooling.py          # Mean pooling, IDF-weighted pooling
├── retriever.py        # Dense retrieval, hybrid fusion
└── features.py         # Semantic similarity features