"""Stanza annotation cache loader.

Reads the on-disk cache produced by the Phase 2 notebook (claims.jsonl, docs.jsonl, titles.jsonl).
The cache is resumable and covers 100% of claims, abstracts, and titles.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple


def read_jsonl(path: Path, skip_bad: bool = False) -> List[dict]:
    """Read a JSON-lines file. With skip_bad=True, undecodable lines are ignored."""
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


def load_annotation_cache(cache_dir: str) -> Tuple[Dict[int, dict], Dict[int, list]]:
    """Load claim and abstract annotations from the Stanza cache.
    
    Returns:
        claim_ann: claim_id -> annotation dict
        doc_ann: doc_id -> list of annotation dicts (one per sentence)
    
    Annotation format:
        {"sents": [[word, ...], ...], "ents": [[text, type, start_char, end_char], ...]}
        word = [text, lemma, upos, xpos, head, deprel, feats]
    """
    cache_dir = Path(cache_dir)
    claims, docs = {}, {}
    
    p = cache_dir / "claims.jsonl"
    if p.exists():
        for rec in read_jsonl(p, skip_bad=True):
            claims[int(rec["key"])] = rec["ann"]
    
    p = cache_dir / "docs.jsonl"
    if p.exists():
        for rec in read_jsonl(p, skip_bad=True):
            docs[int(rec["key"])] = rec["sents"]
    
    return claims, docs


def load_title_cache(cache_dir: str) -> Dict[int, dict]:
    """Load title annotations from the Stanza cache.
    
    Returns:
        title_ann: doc_id -> annotation dict (same format as claim annotation)
    """
    cache_dir = Path(cache_dir)
    out = {}
    p = cache_dir / "titles.jsonl"
    if p.exists():
        for rec in read_jsonl(p, skip_bad=True):
            out[int(rec["key"])] = rec["ann"]
    return out