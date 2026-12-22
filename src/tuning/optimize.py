"""Optuna tuning for logistic regression on training folds only."""

import optuna
from sklearn.model_selection import cross_val_score, StratifiedKFold

from src.models.train import build_logistic_model


def tune_logistic(x, y, *, folds=5, random_state=42, trials=20, max_iter=2000):
    """Maximize mean cross-validation ROC-AUC with a seeded Optuna sampler."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    def objective(trial):
        params = {
            "C": trial.suggest_float("C", 1e-3, 100, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        model = build_logistic_model(
            engineered=True, random_state=random_state, max_iter=max_iter, **params
        )
        return cross_val_score(model, x, y, cv=cv, scoring="roc_auc", error_score="raise").mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=trials)
    return study
