"""Reusable logistic regression training and cross-validation."""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.features.build_features import build_preprocessor
from src.models.evaluate import evaluate_probabilities


def build_logistic_model(*, engineered=False, random_state=42, max_iter=2000, **params):
    """Build an unfitted pipeline with fold-local preprocessing."""
    return Pipeline([
        ("preprocess", build_preprocessor(engineered=engineered)),
        ("model", LogisticRegression(
            random_state=random_state, max_iter=max_iter, **params
        )),
    ])


def evaluate_and_fit(model, x, y, *, folds=5, random_state=42):
    """Evaluate with out-of-fold predictions, then fit on all training rows."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    probabilities = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
    metrics, matrix = evaluate_probabilities(y, probabilities)
    model.fit(x, y)
    return model, metrics, matrix
