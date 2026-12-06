"""Static word embeddings loader with coverage audit.

Supports GloVe, FastText, word2vec via gensim's KeyedVectors.
"""
import numpy as np
from pathlib import Path
from typing import Optional, Set


class EmbeddingModel:
    """Wrapper around gensim KeyedVectors with coverage tracking."""
    
    def __init__(self, model_path: Optional[str] = None, model_name: str = "glove-wiki-gigaword-100"):
        """
        Args:
            model_path: path to saved KeyedVectors file, or None to download
            model_name: gensim model name if downloading
        """
        self.model_name = model_name
        self.model = self._load_model(model_path, model_name)
        self.dim = self.model.vector_size
        self.vocab_size = len(self.model)
        self._oov_words = set()
    
    def _load_model(self, model_path, model_name):
        """Load or download the embedding model."""
        from gensim.models import KeyedVectors
        
        if model_path and Path(model_path).exists():
            return KeyedVectors.load(model_path)
        
        # Download from gensim
        import gensim.downloader as api
        return api.load(model_name)
    
    def get_vector(self, word: str) -> np.ndarray:
        """Get vector for a word, or zero vector if OOV."""
        if word in self.model:
            return self.model[word]
        self._oov_words.add(word)
        return np.zeros(self.dim)
    
    def coverage_audit(self, words: Set[str]) -> dict:
        """Audit coverage on a set of words (e.g., SciFact vocabulary)."""
        total = len(words)
        oov = sum(1 for w in words if w not in self.model)
        return {
            "total_words": total,
            "in_vocab": total - oov,
            "oov": oov,
            "oov_rate": oov / total if total > 0 else 0.0,
            "oov_examples": list(self._oov_words)[:10],
        }
    
    def reset_oov_tracking(self):
        """Reset OOV tracking for a new audit."""
        self._oov_words = set()