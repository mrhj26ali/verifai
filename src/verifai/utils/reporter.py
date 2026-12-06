"""Utilities for saving experiment results to the reports/ directory."""
import json
import pandas as pd
from pathlib import Path

class PhaseReporter:
    def __init__(self, phase_name: str, base_dir: str = "reports"):
        self.phase_dir = Path(base_dir) / phase_name
        self.phase_dir.mkdir(parents=True, exist_ok=True)
        
    def save_json(self, data: dict, filename: str):
        path = self.phase_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"✓ Saved {path}")
            
    def save_csv(self, df: pd.DataFrame, filename: str):
        path = self.phase_dir / filename
        df.to_csv(path, index=True)
        print(f"✓ Saved {path}")
        
    def save_figure(self, fig, filename: str):
        path = self.phase_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved {path}")