# ADR 0001 — Hexagonal architecture with dependency injection

**Status:** Accepted · **Date:** 2026- we are in Phase 1.

## Context
VerifAI is built in phases, swapping the retrieval and verification method at each one while holding the evaluation protocol fixed. Research code for this typically accretes into notebooks where method, data loading, and metrics are entangled, making reuse and trustworthy comparison impossible.

## Decision
Adopt hexagonal architecture (ports and adapters) with constructor dependency injection.
- `core/` holds Pydantic domain models and `typing.Protocol` ports. No heavy dependencies.
- Retrievers, verifiers, and data loaders are adapters implementing those ports.
- `application/` orchestrates ports and never imports a concrete adapter.
- The composition root lives in `interfaces/` or `scripts/`.

## Consequences
**Positive:** One evaluation harness serves every phase; comparisons are apples-to-apples. Adapters are unit-testable in isolation.
**Negative:** More files and indirection than a script. Mitigated by import-linter contracts.