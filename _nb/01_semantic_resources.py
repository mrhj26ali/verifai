# %% [markdown]
# # Phase 3 - 01 | Semantic resources and audits
# No dev scoring here. Checks data + Stanza cache, audits vector coverage (H4 groundwork)
# and WordNet/Lesk decisions, and sanity-checks the LSA space.

# %%
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from verifai.config import load_phase_config
from verifai.pipeline.resources import Resources
from verifai.reporting import ReportWriter

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
cfg = load_phase_config()
res = Resources(cfg)
writer = ReportWriter(cfg["report_phase"])
train, dev = res.splits["train"], res.splits["dev"]
print("corpus:", len(res.corpus), "| splits:", {k: len(v) for k, v in res.splits.items()}, "| has_ann:", res.has_ann)

def save_fig(fig, name):
    writer.save_figure(fig, name)
    display(fig)
    plt.close(fig)

for name, n in (("corpus", 5183), ("train", 809), ("dev", 300), ("test", 300)):
    got = len(res.corpus) if name == "corpus" else len(res.splits[name])
    assert got == n, f"{name}: expected {n}, got {got}"
if not res.has_ann:
    raise RuntimeError("Stanza cache incomplete: run scripts/build_stanza_cache.py first.")

# %% [markdown]
# ## 1. Vocabulary coverage (surface vs lemma tokens, abstracts vs claims)

# %%
from verifai.experiments.audit import coverage_tables, wordnet_cases
t0 = time.time()
cov = coverage_tables(res)
display(cov.round(3))
writer.save_table(cov, "coverage")
print(f"coverage audit in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 2. WordNet / simplified Lesk: decisions on real claims

# %%
cases = wordnet_cases(res, train, n=10)
display(cases)
writer.save_table(cases, "wordnet_cases")
print(cases["decision"].value_counts().to_string())

# %% [markdown]
# ## 3. LSA space sanity

# %%
t0 = time.time()
space = res.lsa()
evr = float(space.svd.explained_variance_ratio_.sum())
print(f"LSA max_k={space.max_k}, variance captured={evr:.3f} ({time.time() - t0:.0f}s)")
writer.save_json({"max_k": space.max_k, "explained_variance_ratio_sum": evr}, "lsa_sanity")

# %% [markdown]
# Next: 02_retrieval_train (pooling scan, LSA k scan, component comparison on train).