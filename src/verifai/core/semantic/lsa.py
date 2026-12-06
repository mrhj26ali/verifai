"""Latent Semantic Analysis (LSA) on frozen TF-IDF matrix.

Fits TruncatedSVD once at max_k, then evaluates smaller k values cheaply.
"""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class LSAIndex:
    """LSA index over a TF-IDF matrix."""
    
    def __init__(self, tfidf_matrix, max_k=500, random_state=42):
        """
        Args:
            tfidf_matrix: scipy sparse matrix (n_docs x n_terms)
            max_k: maximum number of components to fit
            random_state: for reproducibility
        """
        self.tfidf_matrix = tfidf_matrix
        self.max_k = max_k
        self.random_state = random_state
        self._svd_cache = {}
    
    def _fit_svd(self, k):
        """Fit SVD at k components (cached)."""
        if k not in self._svd_cache:
            svd = TruncatedSVD(n_components=k, random_state=self.random_state)
            doc_vectors = svd.fit_transform(self.tfidf_matrix)
            doc_vectors = normalize(doc_vectors)  # L2 normalize for cosine
            self._svd_cache[k] = {
                "svd": svd,
                "doc_vectors": doc_vectors,
            }
        return self._svd_cache[k]
    
    def embed_query(self, query_tfidf, k):
        """Embed a query vector into LSA space at k components."""
        cache = self._fit_svd(k)
        svd = cache["svd"]
        q_vec = svd.transform(query_tfidf)
        return normalize(q_vec)
    
    def score_abstracts(self, query_tfidf, k):
        """Score all abstracts against a query at k components. Returns dense array."""
        cache = self._fit_svd(k)
        doc_vecs = cache["doc_vectors"]
        q_vec = self.embed_query(query_tfidf, k)
        return (q_vec @ doc_vecs.T).toarray().ravel() if hasattr(q_vec, "toarray") else q_vec @ doc_vecs.T
    
    def score_sentences(self, sent_tfidf, query_tfidf, k):
        """Score sentences against a query at k components."""
        cache = self._fit_svd(k)
        svd = cache["svd"]
        sent_vecs = normalize(svd.transform(sent_tfidf))
        q_vec = self.embed_query(query_tfidf, k)
        return (q_vec @ sent_vecs.T).toarray().ravel() if hasattr(q_vec, "toarray") else q_vec @ sent_vecs.T