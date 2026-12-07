import yaml

from verifai.paths import resolve


def load_config(path) -> dict:
    with open(resolve(path), "r", encoding="utf-8-sig") as fh:
        return yaml.safe_load(fh)


def load_phase_config(path="configs/phases/phase3_semantic.yaml") -> dict:
    cfg = load_config(path)
    cfg["data"] = load_config(cfg["data_config"])
    return cfg