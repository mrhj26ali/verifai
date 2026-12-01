# TST — Testing

**TST-01 [R] — Every adapter has a unit test in `tests/unit/`.** No "it's just a wrapper".

**TST-02 [R] — Contract tests are shared across all implementations of a port.**
Write once, get every future adapter tested for free.

**TST-03 [R] — Core is tested with fakes, never real adapters.**
`InMemoryRetriever` returning fixed evidence lives in `tests/conftest.py`.

**TST-04 [CI] — Unit tests never touch network, real dataset, or GPU.**
Tiny synthetic fixtures only. Real-data tests are `@pytest.mark.integration`, separate job.

**TST-05 [R] — Metric code has golden tests with hand-computed expected values.**
If Recall@k is wrong, every conclusion in every phase is wrong.

**TST-06 [R] — Test the bug, not the implementation.**
Every bug fix ships with a regression test that fails before the fix.

**TST-07 [R] — Names state behaviour.**
`test_retrieve_returns_empty_when_claim_has_no_terms`, not `test_retrieve_2`.

**TST-08 [CI] — Coverage ≥90% on `core/` and `application/`.**
Adapters may be lower; contract tests carry them. Coverage is a floor, not proof.

## Port contract test (parametrize over every adapter)
```python
@pytest.fixture(params=["bm25", "tfidf"])
def retriever(request): ...

def test_returns_at_most_top_k(retriever, sample_claim):
    assert len(retriever.retrieve(sample_claim, top_k=3)) <= 3

def test_scores_are_descending(retriever, sample_claim): ...
def test_unknown_claim_returns_empty_not_raise(retriever): ...
```