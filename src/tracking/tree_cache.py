"""Cache tree experiments without invalidating existing LR and SVM runs."""

import hashlib
import json

import mlflow
import pandas as pd

from src.tracking.mlflow_config import configure_tracking, experiment_name, log_training_run
from src.utils.config import PROJECT_ROOT


def run_tree_cached(name, x, y, spec, compute, *, model_name):
    """Reuse a matching completed run or compute and log a new one."""
    configure_tracking()
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
    for obj in (x, y):
        digest.update(pd.util.hash_pandas_object(obj, index=True).values.tobytes())
        digest.update(str(obj.dtypes).encode())
        digest.update(str(getattr(obj, "columns", "")).encode())
    for path in (
        "src/features/build_features.py", "src/models/tree_models.py",
        "src/models/train.py", "src/models/evaluate.py",
        "src/tracking/tree_cache.py", "src/tracking/mlflow_config.py",
    ):
        digest.update(path.encode())
        digest.update((PROJECT_ROOT / path).read_bytes())
    fingerprint = digest.hexdigest()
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
