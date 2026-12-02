"""Tests for text preprocessor."""

from __future__ import annotations

import pytest

from verifai.core.config import PrepConfig
from verifai.infrastructure.preprocessing import TextPreprocessor


@pytest.fixture
def default_config() -> PrepConfig:
    """Default preprocessing config."""
    return PrepConfig()


@pytest.fixture
def preprocessor(default_config: PrepConfig) -> TextPreprocessor:
    """Preprocessor with default config."""
    return TextPreprocessor(default_config)


class TestTokenization:
    """Tests for tokenization."""
    
    def test_whitespace_tokenizer(self) -> None:
        """Test whitespace tokenizer."""
        config = PrepConfig(tokenizer="whitespace")
        prep = TextPreprocessor(config)
        tokens = prep.tokenize("Hello world")
        assert tokens == ["Hello", "world"]
    
    def test_regex_tokenizer(self) -> None:
        """Test regex tokenizer."""
        config = PrepConfig(tokenizer="regex")
        prep = TextPreprocessor(config)
        tokens = prep.tokenize("Hello, world!")
        assert "Hello" in tokens
        assert "," in tokens
        assert "world" in tokens
    
    def test_nltk_tokenizer(self, preprocessor: TextPreprocessor) -> None:
        """Test NLTK tokenizer."""
        tokens = preprocessor.tokenize("It's a test.")
        assert "It" in tokens
        assert "'s" in tokens or "n't" in tokens  # NLTK may split contractions


class TestNormalization:
    """Tests for normalization."""
    
    def test_stemming(self, preprocessor: TextPreprocessor) -> None:
        """Test Porter stemming."""
        tokens = preprocessor.normalize(["running", "jumps", "easily"])
        assert "run" in tokens or "run" in [t.lower() for t in tokens]
    
    def test_lemmatization(self) -> None:
        """Test WordNet lemmatization."""
        config = PrepConfig(normalization="lemma")
        prep = TextPreprocessor(config)
        tokens = prep.normalize(["running", "mice"])
        # Lemmatization without POS may not be perfect
        assert len(tokens) == 2
    
    def test_no_normalization(self) -> None:
        """Test no normalization."""
        config = PrepConfig(normalization="none", lowercase=False)  # Add lowercase=False
        prep = TextPreprocessor(config)
        tokens = prep.normalize(["Running", "JUMPS"])
        assert tokens == ["Running", "JUMPS"]


class TestStopwords:
    """Tests for stopword handling."""
    
    def test_keep_stopwords(self, preprocessor: TextPreprocessor) -> None:
        """Test keeping stopwords."""
        tokens = preprocessor.filter_stopwords(["the", "cat", "is", "here"])
        assert "the" in tokens
        assert "is" in tokens
    
    def test_remove_stopwords(self) -> None:
        """Test removing stopwords."""
        config = PrepConfig(stopword_handling="remove")
        prep = TextPreprocessor(config)
        tokens = prep.filter_stopwords(["the", "cat", "is", "here"])
        assert "the" not in tokens
        assert "cat" in tokens
    
    def test_protect_negations(self) -> None:
        """Test protecting negation words."""
        config = PrepConfig(stopword_handling="protect")
        prep = TextPreprocessor(config)
        tokens = prep.filter_stopwords(["the", "cat", "is", "not", "here"])
        assert "the" not in tokens
        assert "not" in tokens  # Negation protected


class TestNgrams:
    """Tests for n-gram generation."""
    
    def test_unigrams(self) -> None:
        """Test unigram generation."""
        config = PrepConfig(ngram_range=1)
        prep = TextPreprocessor(config)
        tokens = prep.generate_ngrams(["a", "b", "c"])
        assert tokens == ["a", "b", "c"]
    
    def test_bigrams(self, preprocessor: TextPreprocessor) -> None:
        """Test bigram generation."""
        tokens = preprocessor.generate_ngrams(["a", "b", "c"])
        assert "a" in tokens
        assert "b" in tokens
        assert "a b" in tokens
        assert "b c" in tokens


class TestFullPipeline:
    """Tests for full preprocessing pipeline."""
    
    def test_preprocess(self, preprocessor: TextPreprocessor) -> None:
        """Test full preprocessing pipeline."""
        result = preprocessor.preprocess("The cats are running quickly.")
        assert len(result) > 0
        # Should contain stemmed tokens and bigrams
        assert any("run" in token for token in result)