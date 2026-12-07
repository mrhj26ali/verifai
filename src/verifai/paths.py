from pathlib import Path


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


ROOT = project_root()


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p