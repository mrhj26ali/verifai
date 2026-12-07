"""Vocabulary coverage audit (the course's 'inspect vocabulary limits'), incl. gene-like tokens."""
from __future__ import annotations

import re
from collections import Counter

GENE_RE = re.compile(r"^[A-Za-z]+-?\d+[A-Za-z]*$")      # p53, IL6, BRCA1, ...


def is_gene_like(token: str) -> bool:
    return bool(GENE_RE.match(token))


def has_gene(tokens) -> bool:
    return any(is_gene_like(t) for t in tokens)


def coverage_report(token_lists, wv, n_examples: int = 10) -> dict:
    counts = Counter(t for toks in token_lists for t in toks)
    total = sum(counts.values())
    oov_tok = sum(c for t, c in counts.items() if not wv.known(t))
    usable_tok = sum(c for t, c in counts.items() if wv.get(t) is not None)
    oov_types = [t for t in counts if not wv.known(t)]
    genes = [t for t in counts if is_gene_like(t)]
    return {
        "tokens": total, "types": len(counts),
        "token_oov_rate": oov_tok / total if total else 0.0,
        "type_oov_rate": len(oov_types) / len(counts) if counts else 0.0,
        "usable_token_rate": usable_tok / total if total else 0.0,
        "gene_types": len(genes),
        "gene_type_oov_rate": sum(1 for t in genes if not wv.known(t)) / len(genes) if genes else 0.0,
        "top_oov": ", ".join(sorted(oov_types, key=lambda t: -counts[t])[:n_examples]),
    }


def token_coverage(tokens, wv) -> float:
    return sum(1 for t in tokens if wv.get(t) is not None) / len(tokens) if tokens else 0.0