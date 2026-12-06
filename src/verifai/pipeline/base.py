"""Abstract base classes / protocols for the verification pipeline."""
from typing import Protocol, Any
import numpy as np
import pandas as pd


class Retriever(Protocol):
    """Protocol for any retrieval component (Lexical, Syntactic, or Semantic)."""
    def score_abstracts(self, claims: list[dict], corpus: dict) -> np.ndarray: ...
    def score_sentences(self, claim: dict, doc_id: int, corpus: dict) -> np.ndarray: ...


class FeatureExtractor(Protocol):
    """Protocol for feature extraction."""
    def extract(
        self, claims: list[dict], evidence: list[list[str]],
        scores: np.ndarray, corpus: dict,
    ) -> pd.DataFrame: ...


class Classifier(Protocol):
    """Protocol for the final verdict model."""
    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> Any: ...
    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray: ...