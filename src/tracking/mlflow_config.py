"""Local MLflow tracking configuration and run logging."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import sklearn

from src.tracking.model_code import inference_code_path
from src.utils.config import PROJECT_ROOT, load_config


def experiment_name():
    """Return the configured experiment name."""
    return os.getenv("MLFLOW_EXPERIMENT_NAME") or load_config()["tracking"]["experiment_name"]


def local_tracking_uri():
    """Return the project-local SQLite tracking URI."""
    directory = PROJECT_ROOT / "mlflow_store"
    directory.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(directory / 'tracking.db').as_posix()}"


def configure_tracking():
    """Use a local SQLite store unless a tracking URI is supplied."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    override_uri = os.getenv("MLFLOW_TRACKING_URI")
    uri = override_uri or local_tracking_uri()
    mlflow.set_tracking_uri(uri)
    if not override_uri:
        client = mlflow.MlflowClient()
        if client.get_experiment_by_name(experiment_name()) is None:
            artifacts = PROJECT_ROOT / "mlflow_store" / "artifacts"
            artifacts.mkdir(parents=True, exist_ok=True)
            client.create_experiment(experiment_name(), artifact_location=artifacts.as_uri())
    mlflow.set_experiment(experiment_name())


def log_training_run(name, model, metrics, matrix, params, metadata, *, model_name="LogisticRegression", fingerprint=None):
    """Log a fitted pipeline and its training-only cross-validation results."""
    configure_tracking()
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_name": model_name, "evaluation": "training_oof"})
        if fingerprint:
            mlflow.set_tag("experiment_fingerprint", fingerprint)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "confusion_matrix.json").write_text(json.dumps(matrix), encoding="utf-8")
            (directory / "training_metadata.json").write_text(
                json.dumps({**metadata, "sklearn_version": sklearn.__version__}, indent=2),
                encoding="utf-8",
            )
            mlflow.log_artifacts(str(directory), artifact_path="evaluation")
        with inference_code_path() as code_path:
            mlflow.sklearn.log_model(
                model, name="model", serialization_format="cloudpickle",
                code_paths=[code_path],
            )
        return run.info.run_id
