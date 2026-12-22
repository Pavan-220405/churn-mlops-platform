"""Random Forest and XGBoost pipelines and training-only tuning."""

import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier

from src.features.build_features import build_preprocessor


def build_tree_model(algorithm, *, engineered=False, random_state=42, **params):
    """Build a fold-safe tree classification pipeline."""
    if algorithm == "random_forest":
        model = RandomForestClassifier(random_state=random_state, n_jobs=1, **params)
    elif algorithm == "xgboost":
        model = XGBClassifier(
            random_state=random_state, n_jobs=1, tree_method="hist",
            eval_metric="logloss", **params,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([("preprocess", build_preprocessor(engineered=engineered)), ("model", model)])


def tune_tree(algorithm, x, y, *, folds=5, random_state=42, trials=20):
    """Tune the engineered pipeline using mean training CV ROC-AUC."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    def objective(trial):
        if algorithm == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            }
        elif algorithm == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        model = build_tree_model(algorithm, engineered=True, random_state=random_state, **params)
        return cross_val_score(model, x, y, cv=cv, scoring="roc_auc", error_score="raise").mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=trials)
    return study
