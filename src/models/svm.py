"""Linear support vector classification with fold-local preprocessing."""

from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import cross_val_predict, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import optuna

from src.features.build_features import build_preprocessor


def build_svm(*, engineered=False, random_state=42, max_iter=10000, C=1.0, class_weight=None):
    """Build a linear SVM pipeline."""
    return Pipeline([
        ("preprocess", build_preprocessor(engineered=engineered)),
        ("model", LinearSVC(C=C, class_weight=class_weight, random_state=random_state,
                            max_iter=max_iter, dual="auto")),
    ])


def evaluate_svm(model, x, y, *, folds=5, random_state=42):
    """Compute out-of-fold metrics and fit a final training pipeline."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_val_predict(model, x, y, cv=cv, method="decision_function")
    predictions = (scores >= 0).astype(int)
    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }
    matrix = confusion_matrix(y, predictions, labels=[0, 1]).tolist()
    model.fit(x, y)
    return model, metrics, matrix


def tune_svm(x, y, *, folds=5, random_state=42, trials=20, max_iter=10000):
    """Tune the engineered linear SVM using training-only CV ROC-AUC."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", 1e-3, 100, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        model = build_svm(engineered=True, random_state=random_state, max_iter=max_iter, **params)
        return cross_val_score(model, x, y, cv=cv, scoring="roc_auc", error_score="raise").mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=trials)
    return study
