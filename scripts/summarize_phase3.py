import json
import pandas as pd
from verifai.config import load_phase_config
from verifai.reporting import ReportWriter

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
cfg = load_phase_config()
w = ReportWriter(cfg["report_phase"])
T = w.root / "tables"

def t(name, idx=0):
    return pd.read_csv(T / f"{name}.csv", index_col=idx)

def sec(title):
    print("\n" + "=" * 100); print(title); print("=" * 100)

sec("FROZEN")
fz = w.load_json("frozen")
print(json.dumps({k: fz[k] for k in ("lsa_k","pooling","abstract_fusion","sentence_fusion","labeling")}, indent=1))

sec("REPRODUCTION CHECK")
rep = t("reproduction_check"); print(rep.round(4).to_string())
print("max abs diff:", float((rep["reproduced"] - rep["Phase 2"]).abs().max()))

sec("LADDER DEV")
lad = t("ladder_dev"); print(lad.round(4).to_string())

sec("FUNNEL DEV"); print(t("funnel_dev").to_string())
sec("ERROR BREAKDOWN DEV"); print(t("error_breakdown_dev").to_string())
sec("H1 ABSTRACT DEV"); print(t("h1_abstract_dev").round(4).to_string())
sec("H2 SENTENCE DEV"); print(t("h2_sentence_dev").round(4).to_string())
sec("H4 GENE-HEAVY DEV"); print(t("h4_gene_heavy_dev").to_string())

sec("TRAIN FORWARD SELECTION"); print(t("label_forward_train").round(4).to_string())
sec("TRAIN C"); print(t("label_C_train").round(4).to_string())
sec("TRAIN LABELERS"); print(t("labelers_train").round(4).to_string())
sec("TRAIN ABSTRACT FUSION"); print(t("abstract_fusion_train").sort_values("MRR", ascending=False).round(4).to_string())
sec("TRAIN SENTENCE FUSION"); print(t("sentence_fusion_train").sort_values("MRR", ascending=False).round(4).to_string())
sec("TRAIN ABSTRACT COMPONENTS"); print(t("abstract_components_train").round(4).to_string())
sec("TRAIN SENTENCE COMPONENTS"); print(t("sentence_components_train").round(4).to_string())

sec("COVERAGE (claims)")
cov = pd.read_csv(T / "coverage.csv", index_col=[0,1,2])
print(cov.xs("claims", level="scope").round(4).to_string())

sec("WORDNET DECISIONS"); print(t("wordnet_cases")["decision"].value_counts().to_string())

sec("S0 vs PHASE 2 LABELING")
ref = cfg["phase2_reference_dev"]["labeling"]; s0 = lad.loc["S0 Phase 2 frozen (lexical)"]
print(f"S0 acc={s0['Acc (B)']:.4f} (ref {ref['accuracy']}) | f1={s0['Macro-F1 (B)']:.4f} (ref {ref['macro_f1']})")
