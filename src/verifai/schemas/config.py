from pydantic import BaseModel, Field
from pathlib import Path

class DataPaths(BaseModel):
    corpus: str
    train: str
    dev: str
    test: str

class SciFactConfig(BaseModel):
    dataset_name: str = Field(..., description="Name of the dataset")
    version: str = Field(default="1.0", description="Dataset version")
    base_dir: str = Field(..., description="Base directory for the dataset")
    paths: DataPaths

    def get_full_path(self, relative_path: str) -> Path:
        """Helper to resolve full paths dynamically."""
        return Path(self.base_dir) / relative_path