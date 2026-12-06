# Phase 2: Syntactic Analysis + BM25

## Summary
Tested syntactic features (POS, lemmas, chunks, entities, dependencies) and compared BM25 vs TF-IDF.

## Final Configuration
- Abstract recipe: `p1_stem` (same as Phase 1)
- Sentence recipe: `p1_planned` (same as Phase 1)
- Scorer: **BM25** (wins retrieval)
  - Abstract: k1=2.0, b=0.4
  - Sentence: k1=0.9, b=0.4
- Feature groups: `[sim, neg_lex, dir_lex]` (same as Phase 1)
- Classifier: Logistic Regression (C=1.0)

## Dev Results (300 claims)
- **Abstract retrieval** (188 claims with evidence):
  - Top-1: 72.9% | Top-3: 89.4% | Top-10: 95.7% | MRR: **0.807** (↑ from 0.748)
- **Sentence ranking** (209 oracle pairs):
  - Top-1: 52.6% | Top-3: 82.3% | MRR: **0.700** (↑ from 0.670)
- **Labeling**:
  - Accuracy: 0.487 | Macro-F1: **0.447** (↓ from 0.521)
- **Evidence funnel** (188 claims):
  - 188 → 119 → 99 → **79** (↑ from 74)

## Key Findings
1. **BM25 wins retrieval** (MRR 0.807 vs 0.748, fully-correct funnel 79 vs 74)
2. **BM25 loses end-to-end** (Macro-F1 0.447 vs 0.521) — the **calibration paradox**
3. **Syntactic features all rejected** (H1–H4 "no effect")
4. **NO INFO calibration** is the bottleneck: uncalibrated similarity scores break NO INFO detection
5. **Parse quality caveat**: general-domain Stanza mis-tags gene names (same lesson as Phase 1)

## The BM25 Paradox
BM25 raises retrieval + fully-correct funnel but *drops* Macro-F1 because:
- Larger, uncalibrated similarity scores
- More NO INFO claims get verdicts (60/112 → worse)
- CONTRADICT detection doesn't improve (still 15/64)

**→ Phase 3 must add calibrated NO INFO threshold + semantic features**