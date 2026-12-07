"""Saves tables, figures and JSON stages under reports/<phase>/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from verifai.paths import resolve


class ReportWriter:
    def __init__(self, phase: str, base: str = "reports"):
        self.root = resolve(base) / phase

    def _path(self, sub: str, name: str, ext: str) -> Path:
        folder = self.root / sub
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{name}{ext}"

    def save_table(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        df.to_csv(self._path("tables", name, ".csv"), index=True)
        return df

    def save_figure(self, fig, name: str):
        fig.savefig(self._path("figures", name, ".png"), dpi=150, bbox_inches="tight")
        return fig

    def save_json(self, data: dict, name: str, sub: str = "stages") -> Path:
        path = self._path(sub, name, ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        return path

    def load_json(self, name: str, sub: str = "stages") -> dict:
        with open(self._path(sub, name, ".json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def exists(self, name: str, sub: str = "stages") -> bool:
        return self._path(sub, name, ".json").exists()