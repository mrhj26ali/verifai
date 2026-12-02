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

    Implements the RetrieverPort protocol. Fits the TF-IDF vectorizer on the
    corpus (EXP-04: corpus is shared across splits) and retrieves top-k
    abstracts ranked by cosine similarity to the claim.

    Preprocessing matches the draft notebook: title and each sentence are
    preprocessed separately, then their term lists are concatenated. This
    prevents spurious bigrams from crossing title/sentence or
    sentence/sentence boundaries.
    """

    def __init__(self, config: PrepConfig) -> None:
        self.config = config
        self.preprocessor = TextPreprocessor(config)
        self.vectorizer: TfidfVectorizer | None = None
        self.corpus_matrix: np.ndarray | None = None
        self.corpus_docs: list[Abstract] = []
        self._sent_cache: dict[int, np.ndarray] = {}
        self._is_fitted = False

    def _preprocess_abstract(self, abstract: Abstract) -> list[str]:
        """Preprocess an abstract: title and sentences separately, then concatenate."""
        title_terms = self.preprocessor.preprocess(abstract.title)
        sent_terms: list[str] = []
        for sent in abstract.sentences:
            sent_terms.extend(self.preprocessor.preprocess(sent))
        return title_terms + sent_terms

    def fit(self, corpus: Sequence[Abstract]) -> None:
        """Fit the TF-IDF vectorizer on the corpus (EXP-04)."""
        logger.info(f"Fitting TF-IDF retriever on {len(corpus)} abstracts")

        processed_docs = [self._preprocess_abstract(abstract) for abstract in corpus]

        self.vectorizer = TfidfVectorizer(
            analyzer=lambda x: x,
            sublinear_tf=True,
            norm="l2",
        )
        self.corpus_matrix = self.vectorizer.fit_transform(processed_docs)
        self.corpus_docs = list(corpus)
        self._sent_cache.clear()
        self._is_fitted = True

        logger.info(
            f"TF-IDF index built: {self.corpus_matrix.shape[0]} docs x "
            f"{self.corpus_matrix.shape[1]} terms"
        )

    def score_sentences(self, claim_text: str, doc_idx: int) -> np.ndarray:
        """Score each sentence of an abstract against the claim.

        Returns a 1D array of cosine similarities, one per sentence.
        Sentence vectors are cached per abstract (Option A).
        """
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before scoring")

        if doc_idx not in self._sent_cache:
            abstract = self.corpus_docs[doc_idx]
            sent_terms = [self.preprocessor.preprocess(sent) for sent in abstract.sentences]
            if not sent_terms:
                self._sent_cache[doc_idx] = np.array([]).reshape(0, self.corpus_matrix.shape[1])
            else:
                self._sent_cache[doc_idx] = self.vectorizer.transform(sent_terms)

        claim_terms = self.preprocessor.preprocess(claim_text)
        claim_vector = self.vectorizer.transform([claim_terms])
        return cosine_similarity(self._sent_cache[doc_idx], claim_vector).flatten()

    def score_document(self, claim_text: str, doc_idx: int) -> float:
        """Score the whole abstract (title + sentences) against the claim."""
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before scoring")

        abstract = self.corpus_docs[doc_idx]
        doc_terms = self._preprocess_abstract(abstract)
        doc_vector = self.vectorizer.transform([doc_terms])

        claim_terms = self.preprocessor.preprocess(claim_text)
        claim_vector = self.vectorizer.transform([claim_terms])

        return float(cosine_similarity(doc_vector, claim_vector).flatten()[0])

    def retrieve(self, claim: Claim, top_k: int) -> list[Evidence]:
        """Retrieve top-k abstracts ranked by TF-IDF cosine similarity.

        For each retrieved abstract, also scores its sentences and picks the
        top-ranked sentence as the evidence text. Metadata includes sim1,
        sim2, gap (sentence-level), and doc_sim (abstract-level).
        """
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before retrieval")
        if top_k <= 0:
            return []

        claim_terms = self.preprocessor.preprocess(claim.text)
        claim_vector = self.vectorizer.transform([claim_terms])
        similarities = cosine_similarity(claim_vector, self.corpus_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            abstract = self.corpus_docs[idx]
            abstract_score = float(similarities[idx])
            if abstract_score <= 0:
                continue

            # Score sentences within this abstract
            sent_scores = self.score_sentences(claim.text, idx)
            if len(sent_scores) == 0:
                continue

            # Pick top-ranked sentence
            top_sent_idx = int(np.argmax(sent_scores))
            top_sent_score = float(sent_scores[top_sent_idx])
            top_text = abstract.sentences[top_sent_idx]

            # Compute doc_sim (whole abstract vs claim)
            doc_sim = self.score_document(claim.text, idx)

            # Build metadata
            meta: dict[str, float] = {"sim1": top_sent_score, "doc_sim": doc_sim}
            if len(sent_scores) > 1:
                sorted_scores = np.sort(sent_scores)[::-1]
                meta["sim2"] = float(sorted_scores[1])
                meta["gap"] = meta["sim1"] - meta["sim2"]

            results.append(
                Evidence(
                    doc_id=abstract.doc_id,
                    sentence_indices=(top_sent_idx,),
                    relevance_score=abstract_score,
                    text=top_text,
                    metadata=meta,
                )
            )

        return results

    def score_all(self, claims: Sequence[Claim]) -> np.ndarray:
        """Score all claims against all abstracts.

        Returns a matrix of shape (n_claims, n_abstracts) with cosine similarities.
        """
        if not self._is_fitted:
            raise RuntimeError("Retriever must be fitted before scoring")

        processed_claims = [self.preprocessor.preprocess(claim.text) for claim in claims]
        claim_vectors = self.vectorizer.transform(processed_claims)
        return cosine_similarity(claim_vectors, self.corpus_matrix)