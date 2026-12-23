"""Select a threshold on training OOF scores and evaluate one held-out model."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from src.data.preprocessing import make_xy
from src.models.svm import build_svm
from src.models.train import build_logistic_model
from src.models.tree_models import build_tree_model
from src.tracking.mlflow_config import configure_tracking, experiment_name
from src.tracking.model_code import inference_code_path
from src.utils.config import PROJECT_ROOT, load_config


def metrics_at_threshold(y, scores, threshold):
    """Calculate metrics using a specified score threshold."""
    predictions = (scores >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }, confusion_matrix(y, predictions, labels=[0, 1]).tolist()


def candidate_models(client, experiment_id):
    """Rebuild the latest tuned candidates from their logged parameters."""
    names = {
        "lr": "lr-engineered-tuned", "svm": "svm-engineered-tuned",
        "random_forest": "random_forest-engineered-tuned",
        "xgboost": "xgboost-engineered-tuned",
    }
    candidates = {}
    for algorithm, name in names.items():
        runs = client.search_runs(
            [experiment_id], filter_string=f"tags.`mlflow.runName` = '{name}' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"], max_results=1,
        )
        if not runs:
            raise ValueError(f"Missing tuned run: {name}")
        run = runs[0]
        raw = run.data.params
        if algorithm in ("lr", "svm"):
            params = {"C": float(raw["C"]), "class_weight": None if raw["class_weight"] == "None" else raw["class_weight"]}
            params["max_iter"] = int(raw["max_iter"])
            factory = build_logistic_model if algorithm == "lr" else build_svm
            model = factory(engineered=True, random_state=42, **params)
        elif algorithm == "random_forest":
            params = {k: int(raw[k]) for k in ("n_estimators", "max_depth", "min_samples_leaf")}
            params["max_features"] = raw["max_features"]
            model = build_tree_model(algorithm, engineered=True, random_state=42, **params)
        else:
            params = {k: int(raw[k]) for k in ("n_estimators", "max_depth")}
            params.update({k: float(raw[k]) for k in ("learning_rate", "subsample", "colsample_bytree")})
            model = build_tree_model(algorithm, engineered=True, random_state=42, **params)
        candidates[algorithm] = (model, run.info.run_id)
    return candidates


def select_and_evaluate():
    """Reuse a completed selection, or select on training data and test once."""
    configure_tracking()
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name())
    candidates = candidate_models(client, experiment.experiment_id)
    splits = PROJECT_ROOT / load_config()["data"]["splits_dir"]
    digest = hashlib.sha256((splits / "train.csv").read_bytes())
    digest.update((splits / "test.csv").read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(json.dumps({k: v[1] for k, v in candidates.items()}, sort_keys=True).encode())
    for file in ("src/features/build_features.py", "src/models/train.py", "src/models/svm.py", "src/models/tree_models.py"):
        digest.update((PROJECT_ROOT / file).read_bytes())
    fingerprint = digest.hexdigest()
    cached = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.selection_fingerprint = '{fingerprint}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    if cached:
        run = cached[0]
        path = client.download_artifacts(run.info.run_id, "selection/selection.json")
        return json.loads(Path(path).read_text(encoding="utf-8")), run.info.run_id

    x, y = make_xy(pd.read_csv(splits / "train.csv"))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, (model, _) in candidates.items():
        method = "decision_function" if name == "svm" else "predict_proba"
        scores = cross_val_predict(model, x, y, cv=cv, method=method)
        if method == "predict_proba":
            scores = scores[:, 1]
        # Use score quantiles so the grid also covers unbounded SVM margins.
        import numpy as np
        thresholds = np.unique(np.r_[np.quantile(scores, np.linspace(0.02, 0.98, 97)),
                                     0.0 if name == "svm" else 0.5])
        for threshold in thresholds:
            metrics, _ = metrics_at_threshold(y, scores, threshold)
            rows.append({"model": name, "threshold": float(threshold), **metrics})
    ranking = pd.DataFrame(rows).sort_values(["f1", "recall"], ascending=False)
    best = ranking.iloc[0].to_dict()
    selected = best["model"]
    model = candidates[selected][0].fit(x, y)
    # The held-out data is used only after selection is fixed.
    x_test, y_test = make_xy(pd.read_csv(splits / "test.csv"))
    scores = model.decision_function(x_test) if selected == "svm" else model.predict_proba(x_test)[:, 1]
    test_metrics, matrix = metrics_at_threshold(y_test, scores, best["threshold"])
    report = {
        "selected_model": selected, "threshold": best["threshold"],
        "score_type": "decision_function" if selected == "svm" else "probability",
        "training_oof": ranking.groupby("model", sort=False).first().reset_index().to_dict("records"),
        "test_metrics": test_metrics, "test_confusion_matrix": matrix,
    }
    with mlflow.start_run(run_name="final-selection-heldout") as run:
        mlflow.set_tags({"selection_fingerprint": fingerprint, "evaluation": "heldout_test",
                         "selected_model": selected})
        mlflow.log_params({"threshold": best["threshold"], "source_run_id": candidates[selected][1],
                           "selection_metric": "training_oof_f1"})
        mlflow.log_metrics(test_metrics)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            ranking.to_csv(folder / "thresholds.csv", index=False)
            mlflow.log_artifacts(str(folder), artifact_path="selection")
        with inference_code_path() as code_path:
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle",
                                     code_paths=[code_path])
        return report, run.info.run_id
