from pydantic import BaseModel, Field
from typing import Dict, List, Optional

class EvidenceItem(BaseModel):
    sentences: List[int]
    label: str  # "SUPPORT", "CONTRADICT", or "NO INFO"

class Claim(BaseModel):
    id: int
    claim: str
    evidence: Dict[str, List[EvidenceItem]] = Field(default_factory=dict)
    cited_doc_ids: List[int] = Field(default_factory=list)
    label: Optional[str] = None

    def to_pipeline_dict(self) -> dict:
        """Convert to the dictionary format expected by the core retrieval/pipeline modules."""
        ev_dict = {}
        has_ev = False
        for doc_id_str, items in self.evidence.items():
            doc_id = int(doc_id_str)
            sent_ids = sorted(set(s for item in items for s in item.sentences))
            if sent_ids:
                ev_dict[doc_id] = sent_ids
                has_ev = True
        
        label = self.label
        if label is None and has_ev:
            for items in self.evidence.values():
                if items:
                    label = items[0].label
                    break
        if label is None and not has_ev:
            label = "NO INFO"

        return {
            "id": self.id,
            "claim": self.claim,
            "label": label,
            "evidence": ev_dict,
            "gold_docs": sorted(ev_dict.keys()),
            "cited": self.cited_doc_ids,
            "has_evidence": has_ev,
        }

class Abstract(BaseModel):
    doc_id: int
    title: str
    abstract: List[str]

    def to_pipeline_dict(self) -> dict:
        """Convert to the dictionary format expected by the core retrieval modules."""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "sents": self.abstract,
        }