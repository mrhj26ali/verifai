"""Text preprocessing utilities."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Callable

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from verifai.core.config import PrepConfig

logger = logging.getLogger(__name__)

# Negation words to protect when stopword_handling='protect'
NEGATION_WORDS = frozenset({
    "no", "not", "nor", "n't", "never", "without", "neither", "none", "cannot"
})


class TextPreprocessor:
    """Text preprocessor with configurable tokenization and normalization.
    
    Supports multiple tokenizers (whitespace, regex, NLTK),
    normalization methods (stemming, lemmatization),
    and stopword handling strategies.
    """
    
    def __init__(self, config: PrepConfig) -> None:
        """Initialize preprocessor.
        
        Args:
            config: Preprocessing configuration
        """
        self.config = config
        self._setup_tokenizer()
        self._setup_normalizer()
        self._setup_stopwords()
    
    def _setup_tokenizer(self) -> None:
        """Setup tokenizer function."""
        if self.config.tokenizer == "whitespace":
            self._tokenize: Callable[[str], list[str]] = str.split
        elif self.config.tokenizer == "regex":
            pattern = re.compile(r"\w+|[^\w\s]")
            self._tokenize = pattern.findall
        elif self.config.tokenizer == "nltk":
            self._ensure_nltk_resource("punkt_tab", "tokenizers/punkt_tab/english/")
            self._tokenize = word_tokenize
        else:
            raise ValueError(f"Unknown tokenizer: {self.config.tokenizer}")
    
    def _setup_normalizer(self) -> None:
        """Setup normalization functions."""
        if self.config.normalization == "stem":
            self._stemmer = PorterStemmer()
            self._lemmatizer = None
        elif self.config.normalization == "lemma":
            self._ensure_nltk_resource("wordnet", "corpora/wordnet.zip")
            self._stemmer = None
            self._lemmatizer = WordNetLemmatizer()
        elif self.config.normalization == "none":
            self._stemmer = None
            self._lemmatizer = None
        else:
            raise ValueError(f"Unknown normalization: {self.config.normalization}")
    
    def _setup_stopwords(self) -> None:
        """Setup stopword list."""
        if self.config.stopword_handling in {"remove", "protect"}:
            self._ensure_nltk_resource("stopwords", "corpora/stopwords")
            self._stopwords = frozenset(stopwords.words("english"))
        else:
            self._stopwords = frozenset()
    
    @staticmethod
    def _ensure_nltk_resource(resource: str, path: str) -> None:
        """Ensure NLTK resource is downloaded."""
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info(f"Downloading NLTK resource: {resource}")
            nltk.download(resource, quiet=True)
    
    @lru_cache(maxsize=None)
    def _stem(self, word: str) -> str:
        """Stem a word (cached)."""
        return self._stemmer.stem(word, to_lowercase=False)
    
    @lru_cache(maxsize=None)
    def _lemmatize(self, word: str, pos: str = "n") -> str:
        """Lemmatize a word (cached)."""
        return self._lemmatizer.lemmatize(word, pos)
    
    def tokenize(self, text: str) -> list[str]:
        """Tokenize text."""
        return self._tokenize(text)
    
    def normalize(self, tokens: list[str]) -> list[str]:
        """Normalize tokens according to config."""
        result = []
        for token in tokens:
            # Apply lowercase
            word = token.lower() if self.config.lowercase else token
            
            # Apply normalization
            if self.config.normalization == "stem":
                word = self._stem(word)
            elif self.config.normalization == "lemma":
                word = self._lemmatize(word)
            
            result.append(word)
        
        return result
    
    def filter_stopwords(self, tokens: list[str]) -> list[str]:
        """Filter stopwords according to config."""
        if self.config.stopword_handling == "keep":
            return tokens
        
        result = []
        for token in tokens:
            word = token.lower()
            # Protect negation words if configured
            if self.config.stopword_handling == "protect" and word in NEGATION_WORDS:
                result.append(token)
            elif word not in self._stopwords:
                result.append(token)
        
        return result
    
    def generate_ngrams(self, tokens: list[str]) -> list[str]:
        """Generate n-grams according to config."""
        if self.config.ngram_range == 1:
            return tokens
        
        # Unigrams + bigrams
        bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams
    
    def preprocess(self, text: str) -> list[str]:
        """Full preprocessing pipeline.
        
        Args:
            text: Input text
            
        Returns:
            List of preprocessed tokens/n-grams
        """
        tokens = self.tokenize(text)
        tokens = self.filter_stopwords(tokens)
        tokens = self.normalize(tokens)
        return self.generate_ngrams(tokens)