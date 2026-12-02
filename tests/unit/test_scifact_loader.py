"""Tests for SciFact loader."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from verifai.core.errors import DatasetNotFoundError, DuplicateClaimError
from verifai.core.schemas import Label
from verifai.data.scifact import SciFactLoader


@pytest.fixture
def temp_data_dir() -> Path:
    """Create temporary directory with sample SciFact data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir)
        
        # Create corpus.jsonl
        corpus = [
            {"doc_id": 1, "title": "Abstract 1", "abstract": ["Sentence 1", "Sentence 2"]},
            {"doc_id": 2, "title": "Abstract 2", "abstract": ["Sentence 3", "Sentence 4"]},
        ]
        with (data_dir / "corpus.jsonl").open("w") as f:
            for doc in corpus:
                f.write(json.dumps(doc) + "\n")
        
        # Create claims_train.jsonl
        train_claims = [
            {
                "id": 1,
                "claim": "Claim 1",
                "cited_doc_ids": [1],
                "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]},
            },
        ]
        with (data_dir / "claims_train.jsonl").open("w") as f:
            for claim in train_claims:
                f.write(json.dumps(claim) + "\n")
        
        # Create claims_dev.jsonl
        dev_claims = [
            {
                "id": 2,
                "claim": "Claim 2",
                "cited_doc_ids": [2],
                "evidence": {},  # NO INFO
            },
        ]
        with (data_dir / "claims_dev.jsonl").open("w") as f:
            for claim in dev_claims:
                f.write(json.dumps(claim) + "\n")
        
        # Create claims_test.jsonl (add this)
        test_claims = [
            {
                "id": 3,
                "claim": "Claim 3",
                "cited_doc_ids": [1],
                "evidence": {"1": [{"sentences": [1], "label": "CONTRADICT"}]},
            },
        ]
        with (data_dir / "claims_test.jsonl").open("w") as f:
            for claim in test_claims:
                f.write(json.dumps(claim) + "\n")
        
        yield data_dir


def test_load_corpus(temp_data_dir: Path) -> None:
    """Test corpus loading."""
    loader = SciFactLoader(temp_data_dir)
    corpus = loader.load_corpus()
    assert len(corpus) == 2
    assert corpus[0].doc_id == 1
    assert corpus[0].title == "Abstract 1"


def test_load_claims(temp_data_dir: Path) -> None:
    """Test claims loading."""
    loader = SciFactLoader(temp_data_dir)
    train_claims = loader.load_claims("train")
    assert len(train_claims) == 1
    assert train_claims[0].label == Label.SUPPORT
    
    dev_claims = loader.load_claims("dev")
    assert len(dev_claims) == 1
    assert dev_claims[0].label == Label.NEI


def test_missing_files() -> None:
    """Test missing files raise error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(DatasetNotFoundError):
            SciFactLoader(Path(tmpdir))


def test_check_duplicates(temp_data_dir: Path) -> None:
    """Test duplicate detection."""
    loader = SciFactLoader(temp_data_dir)
    
    # Add duplicate claim to dev
    dev_path = temp_data_dir / "claims_dev.jsonl"
    with dev_path.open("a") as f:
        f.write(json.dumps({
            "id": 1,  # Duplicate ID
            "claim": "Duplicate",
            "cited_doc_ids": [1],
            "evidence": {},
        }) + "\n")
    
    splits = loader.load_splits()
    with pytest.raises(DuplicateClaimError):
        loader.check_duplicates(splits)


def test_get_split_statistics(temp_data_dir: Path) -> None:
    """Test split statistics computation."""
    loader = SciFactLoader(temp_data_dir)
    splits = loader.load_splits()
    stats = loader.get_split_statistics(splits)
    
    assert "train" in stats
    assert "dev" in stats
    assert stats["train"]["size"] == 1
    assert stats["dev"]["size"] == 1
    assert Label.SUPPORT.value in stats["train"]["label_distribution"]