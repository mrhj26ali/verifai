"""Semantic retrieval module: LSA, static embeddings, and hybrid search."""
from .lsa import LSAIndex
from .embeddings import EmbeddingModel
from .pooling import mean_pool, idf_weighted_pool, embed_text
from .retriever import DenseRetriever, HybridRetriever
from .features import semantic_similarity_features

__all__ = [
    "LSAIndex",
    "EmbeddingModel",
    "mean_pool",
    "idf_weighted_pool",
    "embed_text",
    "DenseRetriever",
    "HybridRetriever",
    "semantic_similarity_features",
]