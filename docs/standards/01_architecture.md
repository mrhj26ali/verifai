# ARCH — Architecture & Dependency Rule

**ARCH-01 [CI] — Dependencies point inward, always.**
`interfaces → application → core` and `retrievers/verifiers/data/infrastructure → core`.
`core/` imports no other layer. Allowed in core: stdlib, `pydantic`, `typing`. Nothing else.

**ARCH-02 [R] — Ports are `typing.Protocol`, never ABCs.**
Adapters satisfy ports structurally. Do not inherit adapters from ports — that
reintroduces the coupling hexagonal architecture exists to remove.

**ARCH-03 [R] — One file, one responsibility, ~200 lines max.**
Loading data + scoring + plotting is three files. Line count is a smell alarm, not a
target; splitting a cohesive 210-line class is worse than leaving it.

**ARCH-04 [CI] — `application/` never imports an adapter.**
The pipeline receives `RetrieverPort` / `VerifierPort` via `__init__`. It cannot name
`BM25Retriever`, `spacy`, or `torch`.

**ARCH-05 [R] — The composition root lives in `interfaces/` or `scripts/`.**
The only place allowed to know both ports and concrete adapters. Hydra `_target_`
strings are config, not imports — instantiate at the root, pass objects inward.

**ARCH-06 [R] — Adapters translate, they do not decide.**
Adapters convert external formats to domain models and back. Business rules
(what counts as support, how abstention works) live in `core/`.

**ARCH-07 [R] — Heavy resources load lazily.**
`__init__` stores config. Models and indexes load on first use or via `.build()`.
Importing a module must never download a model.

## Enforcement
```toml
[importlinter]
root_package = "verifai"

[[importlinter.contracts]]
name = "Core is pure"
type = "forbidden"
source_modules = ["verifai.core"]
forbidden_modules = ["torch", "transformers", "spacy", "sklearn", "datasets", "numpy",
  "verifai.retrievers", "verifai.verifiers", "verifai.data",
  "verifai.infrastructure", "verifai.application", "verifai.interfaces"]

[[importlinter.contracts]]
name = "Application depends only on ports"
type = "forbidden"
source_modules = ["verifai.application"]
forbidden_modules = ["verifai.retrievers", "verifai.verifiers",
  "verifai.data", "verifai.infrastructure"]
```