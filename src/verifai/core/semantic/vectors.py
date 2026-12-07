"""Static word vectors (GloVe / word2vec / fastText) with a uniform lookup and OOV handling."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from gensim.models import KeyedVectors

from verifai.paths import resolve


class WordVectors:
    def __init__(self, name: str, kv, subword: bool = False):
        self.name, self.kv, self.subword = name, kv, subword
        self.dim = int(kv.vector_size)
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.kv.key_to_index)

    def known(self, token: str) -> bool:
        return token in self.kv.key_to_index or token.lower() in self.kv.key_to_index

    def get(self, token: str):
        """Vector or None. Subword models compose a vector for OOV tokens from character n-grams."""
        if token in self._cache:
            return self._cache[token]
        vec = None
        for cand in dict.fromkeys((token, token.lower())):
            if cand in self.kv.key_to_index:
                vec = self.kv.get_vector(cand)
                break
        if vec is None and self.subword:
            try:
                vec = self.kv.get_vector(token.lower())
            except KeyError:
                vec = None
        if vec is not None:
            vec = np.asarray(vec, dtype=np.float32)
        self._cache[token] = vec
        return vec


def train_domain_vectors(spec: dict, tokenized, seed: int = 42):
    """Unsupervised in-domain vectors from the SciFact corpus text only (no claims, no labels)."""
    from gensim.models import FastText, Word2Vec

    sentences = [tokenized.title[d] for d in tokenized.doc_ids]
    sentences += [s for d in tokenized.doc_ids for s in tokenized.sents[d]]
    sentences = [s for s in sentences if s]
    params = dict(sentences=sentences, vector_size=spec.get("dim", 100), window=spec.get("window", 5),
                  min_count=spec.get("min_count", 2), sg=1, negative=spec.get("negative", 5),
                  epochs=spec.get("epochs", 20), seed=seed, workers=spec.get("workers", 1))
    if spec["algo"] == "fasttext":
        params.update(min_n=spec.get("min_n", 3), max_n=spec.get("max_n", 6), bucket=spec.get("bucket", 200000))
        return FastText(**params).wv
    return Word2Vec(**params).wv


def load_word_vectors(name, spec, cache_dir, tokenized=None, fingerprint="", seed=42) -> WordVectors:
    cache = resolve(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    kind = spec["kind"]
    subword = bool(spec.get("subword", False))
    if kind == "gensim":
        path = cache / f"{name}.kv"
        if path.exists():
            kv = KeyedVectors.load(str(path), mmap="r")
        else:
            os.environ.setdefault("GENSIM_DATA_DIR", str(cache / "gensim-data"))
            import gensim.downloader as api
            kv = api.load(spec["model"])
            kv.save(str(path))
    elif kind == "file":
        path, fmt = resolve(spec["path"]), spec.get("format", "kv")
        if fmt == "kv":
            kv = KeyedVectors.load(str(path), mmap="r")
        elif fmt in ("word2vec_bin", "word2vec_text"):
            kv = KeyedVectors.load_word2vec_format(str(path), binary=(fmt == "word2vec_bin"))
        elif fmt == "facebook":
            from gensim.models.fasttext import load_facebook_vectors
            kv, subword = load_facebook_vectors(str(path)), True
        else:
            raise ValueError(f"Unknown vector file format '{fmt}'")
    elif kind == "train":
        tag = hashlib.md5(json.dumps([spec, fingerprint], sort_keys=True).encode()).hexdigest()[:8]
        path = cache / f"{name}-{tag}.kv"
        if path.exists():
            kv = KeyedVectors.load(str(path))
        else:
            if tokenized is None:
                raise ValueError("Training domain vectors needs the tokenized corpus")
            kv = train_domain_vectors(spec, tokenized, seed)
            kv.save(str(path))
        subword = spec["algo"] == "fasttext"
    else:
        raise ValueError(f"Unknown vector kind '{kind}'")
    return WordVectors(name, kv, subword)