# %% [markdown]
# # Phase 3 - 05 | One-shot DEV evaluation (frozen configuration)
# Ladder: S0 frozen lexical -> S1 semantic abstracts -> S2 semantic sentences ->
# S3 label stage (selected groups / C / class_weight) -> S4 two-stage NO INFO gate.
# R1 = BM25 retrieval + frozen labeler, an external REFERENCE row (not a phase finding).
# The foundation must first reproduce the Phase 2 dev numbers. Do not tune on dev.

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
from verifai.experiments.ladder import (system_definitions, reference_definitions, run_systems,
                                        summary_table, reproduction_check, error_breakdown)
from verifai.experiments.hypotheses import h1_abstract, h2_sentence, h4_gene_heavy
from verifai.evaluation.compare import format_ranks
from verifai.reporting.plots import bar_with_ci, grouped_bars
ev = cfg["evaluation"]
frozen = writer.load_json("frozen")
if writer.exists("dev_run_log"):
    print("WARNING: dev was already scored once. Re-running reproduces the same numbers; do not tune on them.")
scorers = build_scorers(res, frozen["lsa_k"], frozen["pooling"])
print("frozen at:", frozen.get("frozen_at"))
print("abstract fusion:", frozen["abstract_fusion"])
print("sentence fusion:", frozen["sentence_fusion"])

# %% [markdown]
# ## 1. Reproduction check: foundation (S0 retrieval) vs the Phase 2 dev numbers

# %%
rep = reproduction_check(res, scorers, dev)
display(rep.round(3))
writer.save_table(rep, "reproduction_check")
print("max abs difference:", float((rep["reproduced"] - rep["Phase 2"]).abs().max()))

# %% [markdown]
# ## 2. Ascending ladder S0..S4 + BM25 reference R1
# Classifier trained on all of train; dev scored once. Setting A = gold abstract, B = retrieved abstract.

# %%
t0 = time.time()
defs = {**system_definitions(res, frozen), **reference_definitions(res)}
results = run_systems(res, scorers, defs, frozen, train, dev)
summary = summary_table(results, ev["n_boot_f1"], cfg["seed"])
display(summary.round(3))
writer.save_table(summary, "ladder_dev")
print(f"ladder evaluated in {time.time() - t0:.0f}s")
fig = bar_with_ci(list(summary.index), summary["Macro-F1 (B)"].values,
                  title="Dev Macro-F1 (retrieved abstract), one-shot", ylabel="Macro-F1 (B)", figsize=(12, 4))
save_fig(fig, "ladder_dev_f1")

# %%
fun = pd.DataFrame({n: r["funnel"] for n, r in results.items()})
display(fun)
writer.save_table(fun, "funnel_dev")
fig = grouped_bars(list(fun.index), {n: list(fun[n]) for n in fun.columns},
                   title="Evidence funnel on dev", ylabel="claims", figsize=(13, 4))
save_fig(fig, "funnel_dev")

err = error_breakdown(results)
display(err)
writer.save_table(err, "error_breakdown_dev")
fig = grouped_bars(list(err.index), {n: list(err[n]) for n in err.columns},
                   title="First failing stage on dev", ylabel="claims", figsize=(13, 4))
save_fig(fig, "error_breakdown_dev")

# %%
s0_name = "S0 Phase 2 frozen (lexical)"
s3_name = "S3 + semantic label features"
s4_name = "S4 + two-stage NO INFO gate"
s0 = summary.loc[s0_name]
ref = cfg["phase2_reference_dev"]["labeling"]
print(f"S0 dev Acc(B)={s0['Acc (B)']:.3f} (Phase 2: {ref['accuracy']:.3f}) | "
      f"Macro-F1(B)={s0['Macro-F1 (B)']:.3f} (Phase 2: {ref['macro_f1']:.3f})")
print("S0 funnel (Phase 2 reported 188 -> 119 -> 99 -> 79):", results[s0_name]["funnel"])
sem_kept = [g for g in frozen["labeling"]["groups"] if g.startswith("sem_") or g in ("wordnet", "gate")]
print("semantic label groups kept in S3:", sem_kept if sem_kept else "none - label groups stayed lexical")
print("S3 therefore differs from S2 by C =", frozen["labeling"]["C"],
      "and class_weight =", frozen["labeling"]["class_weight"])
print("two-stage gate enabled:", frozen["labeling"]["two_stage"]["enabled"])

# %% [markdown]
# ## 3. Pre-registered hypotheses H1-H4 (paired bootstrap on dev)

# %%
h1 = h1_abstract(res, scorers, frozen, dev)
display(format_ranks(h1, tuple(ev["ks_abstract"])))
writer.save_table(h1, "h1_abstract_dev")

h2 = h2_sentence(res, scorers, frozen, dev)
display(format_ranks(h2, tuple(ev["ks_sentence"])))
writer.save_table(h2, "h2_sentence_dev")

h4 = h4_gene_heavy(res, scorers, dev)
display(h4.round(3))
writer.save_table(h4, "h4_gene_heavy_dev")

h3_row = summary.loc[s4_name] if frozen["labeling"]["two_stage"]["enabled"] else summary.loc[s3_name]
verdicts = {
    "H1": str(h1.loc["selected fusion", "verdict"]),
    "H2": str(h2.loc["selected fusion", "verdict"]),
    "H3": str(h3_row["verdict"]),
}
h4_verdicts = {}
col = "dMRR vs glove (gene-heavy) [95% CI]"
if col in h4.columns:
    for model, s in h4[col].dropna().items():
        try:
            lo = float(s.split("[")[1].split(",")[0])
            hi = float(s.split(",")[1].split("]")[0])
            h4_verdicts[model] = "keep" if lo > 0 else ("worse" if hi < 0 else "no effect")
        except Exception:
            h4_verdicts[model] = "unparsed"
verdicts["H4_per_model"] = h4_verdicts
for k, txt in cfg["hypotheses"].items():
    print(k, "->", verdicts.get(k, h4_verdicts), "|", txt)
writer.save_json({"verdicts": verdicts, "h3_system": h3_row.name}, "hypotheses_dev")

# %% [markdown]
# ## 4. Save the Phase 3 results

# %%
final_name = s4_name if frozen["labeling"]["two_stage"]["enabled"] else s3_name
dev_results = {
    "abstract_retrieval": {"top1": float(h1.loc["selected fusion", "Top-1"]),
                           "mrr": float(h1.loc["selected fusion", "MRR"])},
    "sentence_ranking": {"top1": float(h2.loc["selected fusion", "Top-1"]),
                         "top3": float(h2.loc["selected fusion", "Top-3"]),
                         "mrr": float(h2.loc["selected fusion", "MRR"])},
    "labeling": {"accuracy": float(summary.loc[final_name, "Acc (B)"]),
                 "macro_f1": float(summary.loc[final_name, "Macro-F1 (B)"])},
    "funnel": results[final_name]["funnel"],
    "final_system": final_name,
}
writer.save_json(dev_results, "dev_results")

best_sys = str(summary["Macro-F1 (B)"].idxmax())
summary_json = {
    "frozen": frozen,
    "dev": {n: {"acc_B": float(summary.loc[n, "Acc (B)"]),
                "macro_f1_B": float(summary.loc[n, "Macro-F1 (B)"]),
                "contradict_f1_B": float(summary.loc[n, "CONTRADICT F1 (B)"]),
                "no_info_f1_B": float(summary.loc[n, "NO INFO F1 (B)"]),
                "abs_top1": float(summary.loc[n, "abs Top-1"]),
                "abs_mrr": float(summary.loc[n, "abs MRR"]),
                "funnel": results[n]["funnel"]} for n in summary.index},
    "verdicts": verdicts,
    "semantic_label_groups_kept": sem_kept,
    "best_system_by_f1B": best_sys,
}
writer.save_json(summary_json, "phase3_summary")
if not writer.exists("dev_run_log"):
    writer.save_json({"dev_scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "frozen_at": frozen.get("frozen_at")}, "dev_run_log")

print("H1:", verdicts["H1"], "| H2:", verdicts["H2"], "| H3:", verdicts["H3"])
print("H4 per model vs GloVe (gene-heavy):", h4_verdicts)
print("Best system by dev Macro-F1(B):", best_sys)
print("Final system:", final_name, "->", dev_results["labeling"])
print("All results saved under reports/phase3_semantic/ (tables/, figures/, stages/).")

# %% [markdown]
# Phase 3 complete. For the report read:
# `stages/phase3_summary.json`, `stages/dev_results.json`, `stages/hypotheses_dev.json`,
# `tables/ladder_dev.csv`, `tables/funnel_dev.csv`, `tables/error_breakdown_dev.csv`.
# BM25 (R1) is reported as an external reference only.