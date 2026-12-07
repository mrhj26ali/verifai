# %% [markdown]
# # Phase 3 - 04 | Label stage on TRAIN, then FREEZE
# Forward selection of semantic feature groups, C, class_weight, and the two-stage NO INFO gate
# (gate trained on retrieved abstracts, polarity on gold).
# The frozen configuration is written once; dev is scored only in notebook 05.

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
OVERWRITE_FREEZE = False   # keep False: protects the frozen configuration

def save_fig(fig, name):
    writer.save_figure(fig, name)
    display(fig)
    plt.close(fig)

# %%
from verifai.pipeline.factory import build_scorers, make_verifier
from verifai.experiments.labeling import forward_selection, tune_C, compare_labelers
from verifai.reporting.plots import bar_with_ci
sel = writer.load_json("selection")
scorers = build_scorers(res, sel["lsa_k"], sel["pooling"])
ver = make_verifier(res, scorers, sel["abstract_fusion"], sel["sentence_fusion"])
t0 = time.time()
prep = ver.prepare(train)
print(f"train features prepared in {time.time() - t0:.0f}s")
registry = ver.builder.registry
base_groups = list(cfg["foundation"]["feature_groups"])
print("feature groups available:", list(registry))

# %% [markdown]
# ## 1. Forward selection of semantic groups (train 5-fold CV, setting B)

# %%
fs, kept = forward_selection(res, prep, registry, base_groups)
display(fs.round(3))
writer.save_table(fs, "label_forward_train")
fig = bar_with_ci(list(fs.index), fs["Macro-F1 (B)"].values,
                  title="Forward selection on train (CV, retrieved abstract)", ylabel="Macro-F1 (B)",
                  figsize=(11, 4))
save_fig(fig, "label_forward_train")
print("kept groups:", kept)

# %% [markdown]
# ## 2. Regularisation strength C

# %%
ct, best_C = tune_C(res, prep, registry, kept)
display(ct.round(3))
writer.save_table(ct, "label_C_train")
print("selected C:", best_C)

# %% [markdown]
# ## 3. Three-way vs class_weight vs two-stage NO INFO gate

# %%
lt, (gate_g, pol_g) = compare_labelers(res, prep, registry, kept, best_C, cfg["labeling"]["class_weight_options"])
display(lt.round(3))
writer.save_table(lt, "labelers_train")
print("gate groups:", gate_g)
print("polarity groups:", pol_g)

# %% [markdown]
# ## 4. Freeze
# Rule: among labelers whose paired CI vs the three-way baseline excludes zero ("keep"),
# take the highest Macro-F1(B); if none, keep the baseline. A selected two-stage variant
# enables the gate (S4); otherwise S4 falls back to the three-way labeler.

# %%
ts_cfg = cfg["labeling"]["two_stage"]
rows = lt.reset_index()
keep = rows[rows["verdict"] == "keep"]
if len(keep):
    best = keep.sort_values("Macro-F1 (B)", ascending=False).iloc[0]
else:
    best = rows[rows["step"] == "three-way (selected groups)"].iloc[0]
name = str(best["step"])
use_gate = name.startswith("two-stage")
cw = "balanced" if "balanced" in name else None
frozen = {
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "lsa_k": sel["lsa_k"],
    "pooling": sel["pooling"],
    "abstract_fusion": sel["abstract_fusion"],
    "sentence_fusion": sel["sentence_fusion"],
    "labeling": {
        "groups": list(kept),
        "C": float(best_C),
        "class_weight": cw,
        "selected_labeler": name,
        "two_stage": {
            "enabled": bool(use_gate),
            "gate_groups": list(gate_g),
            "polarity_groups": list(pol_g),
            "gate_train": ts_cfg["gate_train"],
            "polarity_train": ts_cfg["polarity_train"],
            "tau_grid": list(ts_cfg["tau_grid"]),
        },
    },
}
if writer.exists("frozen") and not OVERWRITE_FREEZE:
    print("frozen.json already exists - NOT overwritten (set OVERWRITE_FREEZE=True only on purpose).")
else:
    writer.save_json(frozen, "frozen")
    print("frozen configuration saved to reports/phase3_semantic/stages/frozen.json")
print(json.dumps({k: frozen[k] for k in ("lsa_k", "pooling", "abstract_fusion", "sentence_fusion")}, indent=1))
print(json.dumps(frozen["labeling"], indent=1))

# %% [markdown]
# Dev is now locked. Run 05_dev_evaluation ONCE with the frozen configuration.