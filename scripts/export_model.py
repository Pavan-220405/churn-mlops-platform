"""Export the registered pipeline for portable container serving."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient

from src.tracking.mlflow_config import local_tracking_uri
from src.tracking.model_code import copy_inference_code
from src.utils.config import PROJECT_ROOT


def prepare_model(source: Path, output: Path) -> None:
    """Copy the model and retain only its inference code."""
    def ignore(directory, names):
        ignored = set(shutil.ignore_patterns("__pycache__", "*.pyc")(directory, names))
        if Path(directory) == source:
            ignored.add("code")
        return ignored

    shutil.copytree(source, output, ignore=ignore)
    copy_inference_code(source / "code" / "src", output / "code" / "src")


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or local_tracking_uri())
    name = os.getenv("MODEL_NAME", "Customer-Churn-XGBoost")
    version = os.getenv("MODEL_VERSION", "1")
    output = PROJECT_ROOT / "deployment/model"
    if output.exists():
        raise FileExistsError(f"Remove or archive {output} before exporting again")
    model_version = MlflowClient().get_model_version(name, version)
    threshold = float(model_version.tags["prediction_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid prediction threshold")
    with TemporaryDirectory() as tmp:
        source = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version}", dst_path=tmp
        ))
        prepare_model(source, output)
    (output / "serving_info.json").write_text(
        json.dumps({"name": name, "version": version, "threshold": threshold}, indent=2),
        encoding="utf-8",
    )
    print(f"Exported model to {output}")


if __name__ == "__main__":
    main()
