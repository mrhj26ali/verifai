# Phase 1: Lexical Baseline

## Summary
TF-IDF and BM25 retrieval with lexical features on SciFact.

## Final Configuration
- Abstract recipe: `p1_stem` (Porter stems, unigrams)
- Sentence recipe: `p1_planned` (Porter stems + bigrams)
- Scorer: TF-IDF with sublinear TF
- Sentence target: `any` (rank best gold sentence)
- Feature groups: `[sim, neg_lex, dir_lex]`
- Classifier: Logistic Regression (C=1.0)

## Dev Results (300 claims)
- **Abstract retrieval** (188 claims with evidence):
  - Top-1: 64.4% | Top-3: 83.5% | Top-10: 93.1% | MRR: 0.748
- **Sentence ranking** (209 oracle pairs):
  - Top-1: 49.8% | Top-3: 80.4% | MRR: 0.670
- **Labeling**:
  - Accuracy: 0.553 | Macro-F1: 0.521
- **Evidence funnel** (188 claims):
  - 188 → 117 → 101 → 74
- **Error sources** (74 wrong labels):
  - Retrieval: 53% | Interpretation: 36% | Sentence: 11%

## Key Findings
1. Retrieval is the dominant error source (53% of failures)
2. NO INFO claims are poorly calibrated (60/112 get verdicts)
3. CONTRADICT detection is weak (15/64 correct, F1 ≈ 0.31)
4. Title inclusion + sublinear TF are critical for Phase 1 parity