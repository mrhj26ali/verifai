"""TF-IDF lexical retriever for abstract-level evidence retrieval."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from verifai.core.config import PrepConfig
from verifai.core.protocols import RetrieverPort
from verifai.core.schemas import Abstract, Claim, Evidence
from verifai.infrastructure.preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)


class TfidfRetriever:
    """TF-IDF retriever for abstract-level evidence retrieval.
    
    Implements the RetrieverPort protocol. Fits the TF-IDF vectorizer
    on the corpus (EXP-04: corpus is shared across splits) and retrieves
    top-k abstracts ranked by cosine similarity to the claim.
    
    The planned recipe from the draft notebook:
    - Tokenizer: NLTK word_tokenize
    - Lowercase: True
    - Normalization: Porter stemming
    - Stopwords: keep
    - N-grams: unigrams + bigrams
    """
    
    def __init__(self, config: PrepConfig) -> None:
        """Initialize retriever with preprocessing config.
        
        Args:
            config: Preprocessing configuration (tokenizer, stemming, etc.)
        """
        self.config = config
        self.preprocessor = TextPreprocessor(config)
        self.vectorizer: TfidfVectorizer | None = None
        self.corpus_matrix: np.ndarray | None = None
        self.corpus_docs: list[Abstract] = []
        self._is_fitted = False
    
    def fit(self, corpus: Sequence[Abstract]) -> None:
        """Fit the TF-IDF vectorizer on the corpus.
        
        The corpus is the retrieval index and is legitimately shared
        across all splits (EXP-04). This is not leakage.
        
        Args:
            corpus: List of Abstract objects to index
        """
        logger.info(f"Fitting TF-IDF retriever on {len(corpus)} abstracts")
        
        # Preprocess all abstracts
        processed_docs = []
        for abstract in corpus:
            # Combine title and sentences
            full_text = abstract.title + " " + " ".join(abstract.sentences)
            tokens = self.preprocessor.preprocess(full_text)
            processed_docs.append(tokens)
        
        # Fit TF-IDF vectorizer
        # Use analyzer=lambda x: x because we've already tokenized
        self.vectorizer = TfidfVectorizer(
            analyzer=lambda x: x,
            sublinear_tf=True,  # Apply log normalization to TF
            norm="l2",  # L2 normalization
        )
        self.corpus_matrix = self.vectorizer.fit_transform(processed_docs)
        self.corpus_docs = list(corpus)
        self._is_fitted = True
        
        logger.info(
            f"TF-IDF index built: {self.corpus_matrix.shape[0]} docs x "
            f"{self.corpus_matrix.shape[1]} terms"
        )
    
    def retrieve(self, claim: Claim, top_k: int) -> list[Evidence]:
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before retrieval")
        if top_k <= 0:
            return []
        
        claim_tokens = self.preprocessor.preprocess(claim.text)
        claim_vector = self.vectorizer.transform([claim_tokens])
        similarities = cosine_similarity(claim_vector, self.corpus_matrix).flatten()
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        
        for rank, idx in enumerate(top_indices):
            abstract = self.corpus_docs[idx]
            score = float(similarities[idx])
            if score > 0:
                # Get the top sentence text for the verifier
                if abstract.sentences:
                    top_sent_idx = 0  # Simplification: retriever returns abstract, verifier uses first sentence or we pass abstract text
                    # For Phase 1, we pass the first sentence as the "top evidence" text
                    top_text = abstract.sentences[0]
                else:
                    top_text = abstract.title
                
                # Metadata for the rule-based verifier
                meta = {"sim1": score}
                if rank == 0 and len(similarities) > 1:
                    meta["sim2"] = float(similarities[top_indices[1]])
                    meta["gap"] = meta["sim1"] - meta["sim2"]
                
                results.append(
                    Evidence(
                        doc_id=abstract.doc_id,
                        sentence_indices=(),
                        relevance_score=score,
                        text=top_text,
                        metadata=meta,
                    )
                )
        return results
    
    def score_all(self, claims: Sequence[Claim]) -> np.ndarray:
        """Score all claims against all abstracts.
        
        Useful for computing retrieval metrics (Recall@k, MRR, etc.).
        
        Args:
            claims: List of claims to score
            
        Returns:
            Matrix of shape (n_claims, n_abstracts) with cosine similarities
        """
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before scoring")
        
        # Preprocess all claims
        processed_claims = [
            self.preprocessor.preprocess(claim.text) for claim in claims
        ]
        
        # Transform claims to TF-IDF vectors
        claim_vectors = self.vectorizer.transform(processed_claims)
        
        # Compute cosine similarity matrix
        return cosine_similarity(claim_vectors, self.corpus_matrix)