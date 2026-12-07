"""Semantic layer (Phase 3): LSA, WordNet/Lesk, static word vectors, fusion."""
from .dense import DenseSpace
from .fusion import fuse_matrices, zscore_rows
from .lsa import LSASpace
from .pooling import Pooler
from .vectors import WordVectors, load_word_vectors
from .wordnet import WordNetTools, tagged_lemmas

__all__ = ["DenseSpace", "LSASpace", "Pooler", "WordVectors", "WordNetTools",
           "fuse_matrices", "load_word_vectors", "tagged_lemmas", "zscore_rows"]