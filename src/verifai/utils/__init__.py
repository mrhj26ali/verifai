"""VerifAI utilities: data loading, metrics, reporting."""
from .data_loader import (
    load_scifact_config, load_corpus, load_claims,
    load_corpus_dict, load_claims_dict, get_project_root, PROJECT_ROOT,
)
from .metrics import (
    rank_of, summarize_ranks, bootstrap_ci, paired_bootstrap_stat,
    label_metrics, macro_f1, error_taxonomy, funnel_counts, LABELS,
)
from .reporter import PhaseReporter

__all__ = [
    "load_scifact_config", "load_corpus", "load_claims",
    "load_corpus_dict", "load_claims_dict", "get_project_root", "PROJECT_ROOT",
    "rank_of", "summarize_ranks", "bootstrap_ci", "paired_bootstrap_stat",
    "label_metrics", "macro_f1", "error_taxonomy", "funnel_counts", "LABELS",
    "PhaseReporter",
]