# %% [markdown]
# # Phase 3 - 02 | Retrieval components on TRAIN
# All selection happens on train (505 claims with evidence / 564 sentence pairs).
# BM25 appears only as a reference row. Dev is not touched.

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

# %%
from verifai.pipeline.factory import build_scorers
from verifai.experiments.retrieval import (pooling_scan, lsa_k_scan,
                                           abstract_component_ranks, sentence_component_ranks)
from verifai.evaluation.compare import compare_ranks, format_ranks
from verifai.reporting.plots import bar_with_ci
ev = cfg["evaluation"]
scorers = build_scorers(res)   # default k and pooling, only for the scans below
print("scorers:", list(scorers))

# %% [markdown]
# ## 1. Pooling scheme per model (mean / idf / sif), abstract MRR on train

# %%
t0 = time.time()
pool_table, best_pool = pooling_scan(res, train)
display(pool_table.round(3))
writer.save_table(pool_table, "pooling_scan_train")
print("selected pooling:", best_pool, f"({time.time() - t0:.0f}s)")

# %% [markdown]
# ## 2. LSA dimensionality k

# %%
k_table, best_k = lsa_k_scan(res, train)
display(k_table.round(3))
writer.save_table(k_table, "lsa_k_scan_train")
fig = bar_with_ci([str(k) for k in k_table.index], k_table["MRR"].values,
                  title="LSA abstract MRR on train", ylabel="MRR")
save_fig(fig, "lsa_k_scan_train")
print("selected k:", best_k)

# %% [markdown]
# ## 3. Component comparison with the selected k / pooling
# Baseline = frozen lexical retriever. bm25_ref is an external reference, not a candidate.

# %%
scorers = build_scorers(res, lsa_k=best_k, pooling=best_pool)
abs_r = abstract_component_ranks(res, scorers, train)
abs_tbl = compare_ranks(abs_r, "lexical", tuple(ev["ks_abstract"]), ev["n_boot"], cfg["seed"])
display(format_ranks(abs_tbl, tuple(ev["ks_abstract"])))
writer.save_table(abs_tbl, "abstract_components_train")
fig = bar_with_ci(list(abs_tbl.index), abs_tbl["MRR"].values, abs_tbl["MRR_lo"].values, abs_tbl["MRR_hi"].values,
                  title="Abstract retrieval on train: MRR [95% CI]", ylabel="MRR",
                  highlight="lexical", figsize=(11, 4))
save_fig(fig, "abstract_components_train")

# %%
sent_r = sentence_component_ranks(res, scorers, train)
sent_tbl = compare_ranks(sent_r, "lexical", tuple(ev["ks_sentence"]), ev["n_boot"], cfg["seed"])
display(format_ranks(sent_tbl, tuple(ev["ks_sentence"])))
writer.save_table(sent_tbl, "sentence_components_train")
fig = bar_with_ci(list(sent_tbl.index), sent_tbl["MRR"].values, sent_tbl["MRR_lo"].values, sent_tbl["MRR_hi"].values,
                  title="Sentence ranking on train (oracle abstract): MRR [95% CI]", ylabel="MRR",
                  highlight="lexical", figsize=(11, 4))
save_fig(fig, "sentence_components_train")

# %%
writer.save_json({"lsa_k": int(best_k), "pooling": best_pool}, "components")
print("saved stages/components.json ->", {"lsa_k": int(best_k), "pooling": best_pool})

# %% [markdown]
# Next: 03_fusion_train (CV-tuned lexical+semantic fusion; kept only when the paired CI excludes zero).