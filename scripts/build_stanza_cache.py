"""Rebuild the Phase 2 Stanza cache inside this repo (resumable).

Uses the EXACT Phase 2 settings so annotations are identical:
  - profile "general": tokenize/mwt/pos/lemma/depparse combined(_nocharlm),
    NER ontonotes-ww-multi_nocharlm
  - tokenize_no_ssplit=True  -> each input text stays ONE sentence, so
    abstract sentence indices stay aligned with the SciFact gold annotations.

Output format (same as Phase 2):
  claims.jsonl : {"key": claim_id, "ann": {"sents": [...], "ents": [...]}}
  docs.jsonl   : {"key": doc_id,   "sents": [ann per abstract sentence]}
  titles.jsonl : {"key": doc_id,   "ann": {...}}
  word = [text, lemma, upos, xpos, head(1-based, 0=root), deprel, feats]
  ent  = [text, type, start_char, end_char]

Usage:
  python scripts/build_stanza_cache.py --max-docs 20   # quick smoke test
  python scripts/build_stanza_cache.py                 # full run (~1 h, resumable)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import stanza

from verifai.config import load_phase_config
from verifai.data import load_scifact
from verifai.paths import resolve

EN_GENERAL = {
    "tokenize": "combined_nocharlm",
    "mwt": "combined",
    "pos": "combined_nocharlm",
    "lemma": "combined_nocharlm",
    "depparse": "combined_nocharlm",
    "ner": "ontonotes-ww-multi_nocharlm",
}


def build_pipeline(model_dir: Path, download: bool):
    if download:
        stanza.download("en", model_dir=str(model_dir), processors=EN_GENERAL)
    return stanza.Pipeline(lang="en", dir=str(model_dir), processors=EN_GENERAL,
                           use_gpu=False, download_method=None, verbose=False,
                           tokenize_no_ssplit=True)


def read_jsonl(path: Path):
    out = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # last line may be cut by an interrupted run
    return out


def cached_keys(path: Path):
    return {int(r["key"]) for r in read_jsonl(path)}


def ensure_trailing_newline(path: Path):
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb+") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")


def words_of(doc):
    return [[w.text, w.lemma or w.text, w.upos or "X", w.xpos or "",
             int(w.head) if w.head is not None else 0, w.deprel or "dep", w.feats or ""]
            for s in doc.sentences for w in s.words]


def ents_of(doc):
    try:
        ents = doc.ents
    except AttributeError:
        ents = []
    return [[e.text, e.type, int(e.start_char), int(e.end_char)] for e in ents]


def annotate_texts(nlp, texts):
    out = [None] * len(texts)
    idx = [i for i, t in enumerate(texts) if t and t.strip()]
    if idx:
        docs = nlp([stanza.Document([], text=texts[i].replace("\n", " ")) for i in idx])
        for i, d in zip(idx, docs):
            out[i] = {"sents": [words_of(d)], "ents": ents_of(d)}
    return [o if o is not None else {"sents": [], "ents": []} for o in out]


def annotate_claims(nlp, claims, cache: Path, batch: int):
    path = cache / "claims.jsonl"
    ensure_trailing_newline(path)
    todo = [c for c in claims if c["id"] not in cached_keys(path)]
    print(f"claims: {len(claims) - len(todo)} cached, {len(todo)} to annotate")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            anns = annotate_texts(nlp, [c["claim"] for c in chunk])
            for c, ann in zip(chunk, anns):
                fh.write(json.dumps({"key": c["id"], "ann": ann}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  claims {min(start + batch, len(todo))}/{len(todo)}  ({time.time() - t0:.0f}s)")


def annotate_docs(nlp, corpus, cache: Path, batch_docs: int, max_docs=None):
    path = cache / "docs.jsonl"
    ensure_trailing_newline(path)
    wanted = sorted(corpus)
    if max_docs:
        wanted = wanted[:max_docs]
    done = cached_keys(path)
    todo = [d for d in wanted if d not in done]
    print(f"abstracts: {len(wanted) - len(todo)} cached, {len(todo)} to annotate")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch_docs):
            chunk = todo[start:start + batch_docs]
            texts, spans = [], []
            for d in chunk:
                sents = corpus[d]["sents"]
                spans.append((d, len(sents)))
                texts.extend(sents)
            anns = annotate_texts(nlp, texts)
            pos = 0
            for d, n in spans:
                fh.write(json.dumps({"key": d, "sents": anns[pos:pos + n]}, ensure_ascii=False) + "\n")
                pos += n
            fh.flush()
            if (start // batch_docs) % 10 == 0 or start + batch_docs >= len(todo):
                print(f"  abstracts {min(start + batch_docs, len(todo))}/{len(todo)}  ({(time.time() - t0) / 60:.1f} min)")


def annotate_titles(nlp, corpus, cache: Path, batch: int):
    path = cache / "titles.jsonl"
    ensure_trailing_newline(path)
    todo = [d for d in sorted(corpus) if d not in cached_keys(path)]
    print(f"titles: {len(corpus) - len(todo)} cached, {len(todo)} to annotate")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            anns = annotate_texts(nlp, [corpus[d]["title"] for d in chunk])
            for d, ann in zip(chunk, anns):
                fh.write(json.dumps({"key": d, "ann": ann}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  titles {min(start + batch, len(todo))}/{len(todo)}  ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/stanza_models")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--max-docs", type=int, default=None, help="smoke test on the first N abstracts")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batch-docs", type=int, default=16)
    args = ap.parse_args()

    cfg = load_phase_config()
    corpus, splits = load_scifact(resolve(cfg["data"]["dir"]))
    cache = resolve(cfg["syntactic"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    model_dir = resolve(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    nlp = build_pipeline(model_dir, download=not args.skip_download)
    claims = [c for s in splits.values() for c in s]
    annotate_claims(nlp, claims, cache, args.batch)
    annotate_docs(nlp, corpus, cache, args.batch_docs, args.max_docs)
    if not args.max_docs:
        annotate_titles(nlp, corpus, cache, args.batch)

    ck, dk, tk = cached_keys(cache / "claims.jsonl"), cached_keys(cache / "docs.jsonl"), cached_keys(cache / "titles.jsonl")
    print(f"coverage: claims {len(ck)}/{len(claims)} | abstracts {len(dk)}/{len(corpus)} | titles {len(tk)}/{len(corpus)}")
    if args.max_docs:
        print("NOTE: partial cache (--max-docs). Re-run without it to complete the cache.")
    elif len(ck) == len(claims) and len(dk) == len(corpus) and len(tk) == len(corpus):
        print("cache complete -> Resources.has_ann will be True.")


if __name__ == "__main__":
    main()