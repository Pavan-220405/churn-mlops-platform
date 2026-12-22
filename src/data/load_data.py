"""Read and validate the original Telco CSV without modifying it."""

from pathlib import Path

import pandas as pd

from src.data.validation import validate_dataset
from src.utils.config import PROJECT_ROOT, load_config


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the configured dataset or an explicitly supplied CSV."""
    if path is None:
        path = PROJECT_ROOT / load_config()["data"]["raw_path"]
    frame = pd.read_csv(path)
    validate_dataset(frame)
    return frame
