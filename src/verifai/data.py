"""SciFact loading: corpus + claim splits, normalised for the pipeline.

corpus: {doc_id: {"title": str, "sents": [str, ...]}}
claim:  {"id", "claim", "label", "evidence", "gold_docs", "cited", "has_evidence"}
  evidence: {doc_id: sorted union of gold sentence indices}
  label: SUPPORT / CONTRADICT / NO INFO, or None when the file has no evidence key (test).
"""
from __future__ import annotations

import json
from pathlib import Path

from verifai.constants import NO_INFO

FILE_NAMES = {
    "corpus": ["corpus.jsonl"],
    "train": ["claims_train.jsonl", "train.jsonl"],
    "dev": ["claims_dev.jsonl", "claims_val.jsonl", "dev.jsonl", "val.jsonl"],
    "test": ["claims_test.jsonl", "test.jsonl"],
}


def read_jsonl(path, skip_bad: bool = False):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if not skip_bad:
                    raise
    return out


def find_file(data_dir, names, required: bool = True):
    base = Path(data_dir)
    for name in names:
        p = base / name
        if p.is_file():
            return p
    for name in names:
        hits = sorted(h for h in base.rglob(name) if h.is_file())
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"None of {names} found under {base.resolve()}")
    return None


def load_corpus(path):
    corpus = {}
    for rec in read_jsonl(path):
        sents = [str(s).strip() for s in rec.get("abstract", [])]
        corpus[int(rec["doc_id"])] = {"title": rec.get("title", ""), "sents": sents}
    return corpus


def _norm_claim(rec):
    raw_ev = rec.get("evidence")
    evidence, label = {}, None
    for doc_key, sets in (raw_ev or {}).items():
        sent_ids = sorted({int(i) for s in sets for i in s.get("sentences", [])})
        evidence[int(doc_key)] = sent_ids
        if label is None and sets:
            label = sets[0].get("label")
    if raw_ev is not None and not evidence:
        label = NO_INFO
    return {
        "id": int(rec["id"]),
        "claim": rec["claim"],
        "label": label,
        "evidence": evidence,
        "gold_docs": sorted(evidence),
        "cited": [int(x) for x in rec.get("cited_doc_ids", [])],
        "has_evidence": bool(evidence),
    }


def load_scifact(data_dir="."):
    """Return (corpus, {"train": [...], "dev": [...], "test": [...]})."""
    corpus = load_corpus(find_file(data_dir, FILE_NAMES["corpus"]))
    splits = {}
    for split in ("train", "dev", "test"):
        p = find_file(data_dir, FILE_NAMES[split], required=(split != "test"))
        splits[split] = [_norm_claim(r) for r in read_jsonl(p)] if p else []
    return corpus, splits