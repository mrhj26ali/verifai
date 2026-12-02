"""SciFact dataset loader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from verifai.core.errors import DatasetNotFoundError, DuplicateClaimError
from verifai.core.schemas import Abstract, Claim, Evidence, Label

logger = logging.getLogger(__name__)


class SciFactLoader:
    """Loader for the SciFact dataset.
    
    Handles label mapping, duplicate detection, and split statistics.
    The corpus is shared across splits (EXP-04); only claims are partitioned.
    """
    
    def __init__(self, data_dir: Path) -> None:
        """Initialize loader.
        
        Args:
            data_dir: Directory containing SciFact jsonl files
        """
        self.data_dir = Path(data_dir)
        self._validate_data_dir()
    
    def _validate_data_dir(self) -> None:
        """Validate that required files exist."""
        required = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]
        missing = [f for f in required if not (self.data_dir / f).exists()]
        if missing:
            raise DatasetNotFoundError(f"Missing files in {self.data_dir}: {missing}")
    
    def _read_jsonl(self, filename: str) -> list[dict[str, Any]]:
        """Read a jsonl file."""
        path = self.data_dir / filename
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    
    def _parse_abstract(self, doc: dict[str, Any]) -> Abstract:
        """Parse a corpus document into an Abstract."""
        return Abstract(
            doc_id=doc["doc_id"],
            title=doc["title"],
            sentences=tuple(doc["abstract"]),
        )
    
    def _parse_claim(self, claim_dict: dict[str, Any]) -> Claim:
        """Parse a claim dict into a Claim model.
        
        Flattens the evidence structure and maps labels.
        """
        # Map label
        label = Label.from_string(self._determine_label(claim_dict))
        
        # Flatten evidence
        evidence_list = []
        for doc_id_str, evidence_entries in claim_dict.get("evidence", {}).items():
            doc_id = int(doc_id_str)
            for entry in evidence_entries:
                evidence_list.append(
                    Evidence(
                        doc_id=doc_id,
                        sentence_indices=tuple(entry["sentences"]),
                    )
                )
        
        return Claim(
            id=claim_dict["id"],
            text=claim_dict["claim"],
            cited_doc_ids=tuple(claim_dict["cited_doc_ids"]),
            label=label,
            evidence=tuple(evidence_list),
        )
    
    def _determine_label(self, claim_dict: dict[str, Any]) -> str:
        """Determine claim label from evidence.
        
        Returns the majority label across all evidence entries.
        Returns 'NO INFO' if no evidence exists.
        """
        evidence = claim_dict.get("evidence", {})
        if not evidence:
            return "NO INFO"
        
        # Collect all labels
        labels = []
        for entries in evidence.values():
            for entry in entries:
                labels.append(entry["label"])
        
        if not labels:
            return "NO INFO"
        
        # Return majority label
        from collections import Counter
        return Counter(labels).most_common(1)[0][0]
    
    def load_corpus(self) -> list[Abstract]:
        """Load the full corpus.
        
        The corpus is shared across all splits (EXP-04).
        """
        docs = self._read_jsonl("corpus.jsonl")
        logger.info(f"Loaded corpus: {len(docs)} abstracts")
        return [self._parse_abstract(doc) for doc in docs]
    
    def load_claims(self, split: str) -> list[Claim]:
        """Load claims for a specific split.
        
        Args:
            split: One of 'train', 'dev', 'test'
        """
        filename = f"claims_{split}.jsonl"
        claims_dicts = self._read_jsonl(filename)
        logger.info(f"Loaded {split} split: {len(claims_dicts)} claims")
        return [self._parse_claim(c) for c in claims_dicts]
    
    def load_splits(self) -> dict[str, list[Claim]]:
        """Load all splits (train, dev, test).
        
        Returns:
            Dict mapping split name to list of claims
        """
        splits = {}
        for split in ["train", "dev", "test"]:
            splits[split] = self.load_claims(split)
        return splits
    
    def check_duplicates(self, splits: dict[str, list[Claim]]) -> int:
        """Check for duplicate claims across splits.
        
        Args:
            splits: Dict of split name to claims
            
        Returns:
            Number of duplicate claims found
            
        Raises:
            DuplicateClaimError: If duplicates are found (EXP-05)
        """
        claim_ids = {}
        duplicates = 0
        
        for split_name, claims in splits.items():
            for claim in claims:
                if claim.id in claim_ids:
                    logger.warning(
                        f"Duplicate claim ID {claim.id} in {split_name} "
                        f"(also in {claim_ids[claim.id]})"
                    )
                    duplicates += 1
                else:
                    claim_ids[claim.id] = split_name
        
        if duplicates > 0:
            raise DuplicateClaimError(f"Found {duplicates} duplicate claims across splits")
        
        logger.info("No duplicate claims found across splits")
        return duplicates
    
    def get_split_statistics(self, splits: dict[str, list[Claim]]) -> dict[str, Any]:
        """Compute statistics for each split.
        
        Returns:
            Dict with split sizes and label distributions
        """
        stats = {}
        for split_name, claims in splits.items():
            label_counts = {}
            for label in Label:
                label_counts[label.value] = sum(1 for c in claims if c.label == label)
            
            stats[split_name] = {
                "size": len(claims),
                "label_distribution": label_counts,
            }
        
        logger.info(f"Split statistics: {stats}")
        return stats