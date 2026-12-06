"""Dense and hybrid retrieval over embeddings."""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict


class DenseRetriever:
    """Dense retrieval using pre-computed embeddings."""
    
    def __init__(self, doc_embeddings: np.ndarray, sent_embeddings: Dict[int, np.ndarray]):
        """
        Args:
            doc_embeddings: (n_docs, dim) array of abstract embeddings
            sent_embeddings: {doc_id: (n_sents, dim) array of sentence embeddings}
        """
        self.doc_embeddings = doc_embeddings
        self.sent_embeddings = sent_embeddings
    
    def score_abstracts(self, query_embedding: np.ndarray) -> np.ndarray:
        """Score all abstracts against a query. Returns dense array."""
        return cosine_similarity(query_embedding.reshape(1, -1), self.doc_embeddings).ravel()
    
    def score_sentences(self, query_embedding: np.ndarray, doc_id: int) -> np.ndarray:
        """Score all sentences of an abstract against a query."""
        if doc_id not in self.sent_embeddings:
            return np.zeros(0)
        sent_vecs = self.sent_embeddings[doc_id]
        return cosine_similarity(query_embedding.reshape(1, -1), sent_vecs).ravel()


class HybridRetriever:
    """Hybrid retrieval: BM25 ⊕ dense fusion via Reciprocal Rank Fusion (RRF)."""
    
    def __init__(self, lexical_scores: np.ndarray, dense_scores: np.ndarray, k=60):
        """
        Args:
            lexical_scores: (n_queries, n_docs) from BM25/TF-IDF
            dense_scores: (n_queries, n_docs) from dense retriever
            k: RRR constant (default 60)
        """
        self.lexical_scores = lexical_scores
        self.dense_scores = dense_scores
        self.k = k
    
    def rrf_fusion(self) -> np.ndarray:
        """Fuse scores via Reciprocal Rank Fusion. Returns fused scores."""
        # Convert scores to ranks
        lexical_ranks = np.argsort(-self.lexical_scores, axis=1)
        dense_ranks = np.argsort(-self.dense_scores, axis=1)
        
        n_queries, n_docs = self.lexical_scores.shape
        fused = np.zeros((n_queries, n_docs))
        
        for q in range(n_queries):
            for rank, doc_idx in enumerate(lexical_ranks[q]):
                fused[q, doc_idx] += 1.0 / (self.k + rank + 1)
            for rank, doc_idx in enumerate(dense_ranks[q]):
                fused[q, doc_idx] += 1.0 / (self.k + rank + 1)
        
        return fused