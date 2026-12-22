"""Load project configuration relative to the repository root."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """Read the YAML configuration, defaulting to the project configuration."""
    config_path = path if path is not None else PROJECT_ROOT / "configs/config.yaml"
    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
