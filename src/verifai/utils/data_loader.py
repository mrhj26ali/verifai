"""SciFact data loader with path resolution from anywhere in the repo."""
import json
from pathlib import Path
import yaml
from ..schemas.config import SciFactConfig
from ..schemas.claim import Claim, Abstract


def get_project_root() -> Path:
    """Walk up from this file until we find pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = get_project_root()


def load_scifact_config(config_path: str | None = None) -> SciFactConfig:
    """Load and validate the dataset configuration."""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "data" / "scifact.yaml"
    else:
        p = Path(config_path)
        config_path = p if p.is_absolute() else PROJECT_ROOT / p

    with open(config_path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    if "base_dir" in raw_config and not Path(raw_config["base_dir"]).is_absolute():
        raw_config["base_dir"] = str(PROJECT_ROOT / raw_config["base_dir"])

    return SciFactConfig(**raw_config)


def load_corpus(config: SciFactConfig) -> list[Abstract]:
    """Load the SciFact corpus as Pydantic models."""
    corpus_path = config.get_full_path(config.paths.corpus)
    with open(corpus_path, "r", encoding="utf-8") as f:
        return [Abstract(**json.loads(line)) for line in f if line.strip()]


def load_claims(config: SciFactConfig, split: str = "dev") -> list[Claim]:
    """Load claims for a specific split (train, dev, test)."""
    claims_path = config.get_full_path(getattr(config.paths, split))
    with open(claims_path, "r", encoding="utf-8") as f:
        return [Claim(**json.loads(line)) for line in f if line.strip()]


def load_corpus_dict(config: SciFactConfig) -> dict:
    """Returns {doc_id: {"doc_id": int, "title": str, "sents": list[str]}} for core modules."""
    corpus = load_corpus(config)
    return {a.doc_id: a.to_pipeline_dict() for a in corpus}


def load_claims_dict(config: SciFactConfig, split: str = "dev") -> list[dict]:
    """Returns list of claim dictionaries ready for the pipeline."""
    claims = load_claims(config, split)
    return [c.to_pipeline_dict() for c in claims]