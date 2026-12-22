"""Reuse completed MLflow experiments with identical inputs and settings."""

import hashlib
import json

import mlflow
import pandas as pd

from src.tracking.mlflow_config import configure_tracking, experiment_name, log_training_run
from src.utils.config import PROJECT_ROOT


def experiment_fingerprint(x, y, spec):
    """Hash training data, experiment settings and relevant implementation files."""
    digest = hashlib.sha256()
    digest.update(json.dumps(spec, sort_keys=True).encode())
    for obj in (x, y):
        digest.update(pd.util.hash_pandas_object(obj, index=True).values.tobytes())
        digest.update(str(obj.dtypes).encode())
        digest.update(str(getattr(obj, "columns", "")).encode())
    files = [
        "src/features/build_features.py", "src/data/validation.py",
        "src/models/evaluate.py", "src/tracking/mlflow_config.py",
        "src/tracking/run_cache.py",
    ]
    if spec["algorithm"] == "lr":
        files += ["src/models/train.py", "src/tuning/optimize.py"]
    elif spec["algorithm"] == "svm":
        files += ["src/models/svm.py"]
    else:
        raise ValueError("Unsupported algorithm")
    for name in files:
        digest.update(name.encode())
        digest.update((PROJECT_ROOT / name).read_bytes())
    return digest.hexdigest()


def run_cached(name, x, y, spec, compute, *, model_name):
    """Compute and log only when no matching finished run exists."""
    configure_tracking()
    fingerprint = experiment_fingerprint(x, y, spec)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name())
    matches = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.experiment_fingerprint = '{fingerprint}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    if matches:
        run = matches[0]
        print(f"Reusing {name} ({run.info.run_id})")
        return {"experiment": name, **run.data.metrics, "run_id": run.info.run_id}
    model, metrics, matrix, params, metadata = compute()
    run_id = log_training_run(
        name, model, metrics, matrix, params, metadata,
        model_name=model_name, fingerprint=fingerprint,
    )
    return {"experiment": name, **metrics, "run_id": run_id}
