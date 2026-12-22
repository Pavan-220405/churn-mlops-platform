"""Construct a reusable, fold-safe feature preprocessing transformer."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.validation import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED_NUMERIC = ("service_count", "support_count", "is_monthly_contract")
ENGINEERED_CATEGORICAL = ("tenure_band",)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic features using only information in each customer row."""
    result = frame.copy()
    tenure = pd.to_numeric(result["tenure"], errors="raise")
    if (tenure < 0).any():
        raise ValueError("tenure must be nonnegative")
    result["tenure_band"] = pd.cut(
        tenure, bins=[-1, 12, 24, 48, float("inf")],
        labels=["0-12", "13-24", "25-48", "49+"],
    ).astype("object")
    add_ons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
               "TechSupport", "StreamingTV", "StreamingMovies"]
    result["service_count"] = (
        result["PhoneService"].eq("Yes").astype(int)
        + result["InternetService"].isin(["DSL", "Fiber optic"]).astype(int)
        + result[add_ons].eq("Yes").sum(axis=1)
    )
    result["support_count"] = result[["OnlineSecurity", "TechSupport"]].eq("Yes").sum(axis=1)
    result["is_monthly_contract"] = result["Contract"].eq("Month-to-month").astype(int)
    return result


def coerce_numeric(values: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric strings and whitespace to numbers and missing values."""
    return values.apply(pd.to_numeric, errors="coerce").astype(float)


def build_preprocessor(*, engineered: bool = False) -> Pipeline:
    """Build an unfitted transformer; fit it only on training folds."""
    numeric = Pipeline([
        ("numeric", FunctionTransformer(coerce_numeric, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric_cols = list(NUMERIC_FEATURES) + (list(ENGINEERED_NUMERIC) if engineered else [])
    categorical_cols = list(CATEGORICAL_FEATURES) + (list(ENGINEERED_CATEGORICAL) if engineered else [])
    columns = ColumnTransformer([
        ("numeric", numeric, numeric_cols),
        ("categorical", categorical, categorical_cols),
    ], remainder="drop")
    steps = []
    if engineered:
        steps.append(("engineer", FunctionTransformer(add_engineered_features)))
    steps.append(("columns", columns))
    return Pipeline(steps)
