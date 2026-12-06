"""Pooling strategies for word embeddings → document/sentence vectors."""
import numpy as np
from typing import List, Optional


def mean_pool(vectors: List[np.ndarray]) -> np.ndarray:
    """Simple mean pooling. Returns zero vector if empty."""
    if not vectors:
        return np.zeros_like(vectors[0]) if vectors else np.zeros(100)
    return np.mean(vectors, axis=0)


def idf_weighted_pool(vectors: List[np.ndarray], idf_weights: List[float]) -> np.ndarray:
    """IDF-weighted mean pooling. Returns zero vector if empty."""
    if not vectors:
        return np.zeros_like(vectors[0]) if vectors else np.zeros(100)
    weights = np.array(idf_weights)
    weighted = np.array(vectors) * weights[:, np.newaxis]
    return np.sum(weighted, axis=0) / (np.sum(weights) + 1e-12)


def embed_text(text: str, embedding_model, tokenizer, idf_dict: Optional[dict] = None) -> np.ndarray:
    """Embed a text using mean or IDF-weighted pooling.
    
    Args:
        text: input text
        embedding_model: EmbeddingModel instance
        tokenizer: function that returns list of tokens
        idf_dict: optional {word: idf_weight} for IDF-weighted pooling
    """
    tokens = tokenizer(text)
    vectors = []
    weights = []
    
    for tok in tokens:
        vec = embedding_model.get_vector(tok.lower())
        if np.any(vec):  # not OOV
            vectors.append(vec)
            if idf_dict:
                weights.append(idf_dict.get(tok.lower(), 1.0))
            else:
                weights.append(1.0)
    
    if idf_dict:
        return idf_weighted_pool(vectors, weights)
    else:
        return mean_pool(vectors)