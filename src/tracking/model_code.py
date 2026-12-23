"""Package the Python modules needed to deserialize the churn pipeline."""

import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from src.utils.config import PROJECT_ROOT

INFERENCE_FILES = (
    "__init__.py",
    "data/__init__.py",
    "data/validation.py",
    "features/__init__.py",
    "features/build_features.py",
)


def copy_inference_code(source: Path, destination: Path) -> None:
    """Copy the inference modules from a source package into a new package."""
    for relative in INFERENCE_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)


@contextmanager
def inference_code_path():
    """Provide an MLflow code path with the original package name."""
    with TemporaryDirectory() as temporary:
        package = Path(temporary) / "src"
        copy_inference_code(PROJECT_ROOT / "src", package)
        yield str(package)
