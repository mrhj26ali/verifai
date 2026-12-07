# %% [markdown]
# # Phase 3 - 03 | Fusion selection on TRAIN
# BEIR-style caution: semantic signals are FUSED with the lexical anchor, never swapped in.
# A fusion is selected only if its paired-bootstrap MRR gain over lexical excludes zero.
# Dev is not touched here.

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
from verifai.experiments.retrieval import (abstract_fusion_search, sentence_fusion_search, pick_fusion,
                                           abstract_component_ranks, sentence_component_ranks)
from verifai.evaluation.compare import compare_ranks, format_ranks
from verifai.reporting.plots import bar_with_ci
ev = cfg["evaluation"]
comp = writer.load_json("components")
scorers = build_scorers(res, lsa_k=comp["lsa_k"], pooling=comp["pooling"])
print("using components:", comp)

# %% [markdown]
# ## 1. Abstract retrieval: fusion search (z-score and RRF, weights tuned by 5-fold CV)

# %%
t0 = time.time()
ranks_a, weights_a = abstract_fusion_search(res, scorers, train)
base_a = {"lexical": abstract_component_ranks(res, scorers, train)["lexical"]}
abs_tbl = compare_ranks({**base_a, **ranks_a}, "lexical", tuple(ev["ks_abstract"]), ev["n_boot"], cfg["seed"])
display(format_ranks(abs_tbl, tuple(ev["ks_abstract"])))
writer.save_table(abs_tbl, "abstract_fusion_train")
abs_sel = pick_fusion(abs_tbl, weights_a, "lexical")
print("abstract fusion selected:", abs_sel, f"({time.time() - t0:.0f}s)")
fig = bar_with_ci(list(abs_tbl.index), abs_tbl["MRR"].values, abs_tbl["MRR_lo"].values, abs_tbl["MRR_hi"].values,
                  title="Abstract fusion on train: MRR [95% CI]", ylabel="MRR",
                  highlight=abs_sel["name"], figsize=(13, 4))
save_fig(fig, "abstract_fusion_train")

# %% [markdown]
# ## 2. Sentence ranking: fusion search (oracle abstract, train pairs)

# %%
t0 = time.time()
ranks_s, weights_s = sentence_fusion_search(res, scorers, train)
base_s = {"lexical": sentence_component_ranks(res, scorers, train)["lexical"]}
sent_tbl = compare_ranks({**base_s, **ranks_s}, "lexical", tuple(ev["ks_sentence"]), ev["n_boot"], cfg["seed"])
display(format_ranks(sent_tbl, tuple(ev["ks_sentence"])))
writer.save_table(sent_tbl, "sentence_fusion_train")
sent_sel = pick_fusion(sent_tbl, weights_s, "lexical")
print("sentence fusion selected:", sent_sel, f"({time.time() - t0:.0f}s)")
fig = bar_with_ci(list(sent_tbl.index), sent_tbl["MRR"].values, sent_tbl["MRR_lo"].values, sent_tbl["MRR_hi"].values,
                  title="Sentence fusion on train: MRR [95% CI]", ylabel="MRR",
                  highlight=sent_sel["name"], figsize=(13, 4))
save_fig(fig, "sentence_fusion_train")

# %%
selection = {**comp, "abstract_fusion": abs_sel, "sentence_fusion": sent_sel}
writer.save_json(selection, "selection")
print(json.dumps(selection, indent=1))

# %% [markdown]
# Next: 04_labeling_freeze (semantic label features, C, class_weight, NO INFO gate; then FREEZE).