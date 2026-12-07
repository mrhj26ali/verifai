"""Lazy, cached access to data, annotations, lexical indexes and semantic spaces."""
from __future__ import annotations

from verifai.core.lexical import LexicalIndex
from verifai.core.semantic.dense import DenseSpace
from verifai.core.semantic.lsa import LSASpace
from verifai.core.semantic.pooling import Pooler
from verifai.core.semantic.text_units import tokenize_corpus
from verifai.core.semantic.vectors import load_word_vectors
from verifai.core.semantic.wordnet import WordNetTools
from verifai.core.syntactic import load_annotation_cache, load_title_cache
from verifai.data import load_scifact
from verifai.paths import resolve


class Resources:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.corpus, self.splits = load_scifact(resolve(cfg["data"]["dir"]))
        self.doc_ids = sorted(self.corpus)
        self.doc_pos = {d: i for i, d in enumerate(self.doc_ids)}
        cache = resolve(cfg["syntactic"]["cache_dir"])
        self.claim_ann, self.doc_ann = load_annotation_cache(str(cache))
        self.title_ann = load_title_cache(str(cache))
        claims = [c for s in self.splits.values() for c in s]
        self.has_ann = bool(self.claim_ann) and all(c["id"] in self.claim_ann for c in claims) and all(
            d in self.doc_ann and len(self.doc_ann[d]) == len(self.corpus[d]["sents"]) and d in self.title_ann
            for d in self.corpus)
        self.pooling: dict = {}
        self._lex, self._tok, self._wv, self._dense, self._lsa, self._wn = {}, {}, {}, {}, None, None

    # ---- lexical --------------------------------------------------------------------------
    def lexical_index(self, recipe: str):
        if recipe not in self._lex:
            self._lex[recipe] = LexicalIndex(self.corpus, recipe).index
        return self._lex[recipe]

    # ---- tokens / vectors -----------------------------------------------------------------
    def tokenized(self, source: str, drop_stopwords: bool = False):
        key = (source, drop_stopwords)
        if key not in self._tok:
            self._tok[key] = tokenize_corpus(self.corpus, source, self.doc_ann, self.title_ann, drop_stopwords)
        return self._tok[key]

    @property
    def emb_cfg(self) -> dict:
        return self.cfg["semantic"]["embeddings"]

    def enabled_models(self) -> list:
        return [n for n, s in self.emb_cfg["models"].items() if s.get("enabled", False)]

    def vectors(self, name: str):
        if name not in self._wv:
            emb, spec = self.emb_cfg, self.emb_cfg["models"][name]
            tok = self.tokenized(emb["token_source"], emb["drop_stopwords"]) if spec["kind"] == "train" else None
            self._wv[name] = load_word_vectors(name, spec, emb["cache_dir"], tok,
                                               f"{emb['token_source']}-{emb['drop_stopwords']}", self.cfg["seed"])
        return self._wv[name]

    def dense(self, name: str, scheme: str | None = None) -> DenseSpace:
        emb = self.emb_cfg
        scheme = scheme or self.pooling.get(name) or emb["pooling"]["scheme"]
        key = (name, scheme)
        if key not in self._dense:
            tok = self.tokenized(emb["token_source"], emb["drop_stopwords"])
            pooler = Pooler(self.vectors(name), scheme, emb["pooling"]["sif_a"],
                            emb["pooling"].get("remove_pc")).fit(tok, self.cfg["seed"])
            self._dense[key] = DenseSpace.build(f"{name}_{scheme}", pooler, tok)
        return self._dense[key]

    # ---- LSA / WordNet --------------------------------------------------------------------
    def lsa(self) -> LSASpace:
        if self._lsa is None:
            c = self.cfg["semantic"]["lsa"]
            self._lsa = LSASpace(self.lexical_index(c["recipe"]), c["max_k"], c["n_iter"], self.cfg["seed"])
        return self._lsa

    def wordnet(self):
        w = self.cfg["wordnet"]
        if not (w["enabled"] and self.has_ann):
            return None
        if self._wn is None:
            self._wn = WordNetTools(w["max_senses"], w["min_overlap"], w["max_synonyms"])
        return self._wn