"""Validate the Telco dataset before splitting or transforming it."""

import pandas as pd

NUMERIC_FEATURES = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_MAP = {"No": 0, "Yes": 1}


def validate_dataset(frame: pd.DataFrame) -> None:
    """Reject missing columns, invalid targets, duplicate IDs and bad numbers."""
    required = set(FEATURES) | {"customerID", "Churn"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset is empty")
    ids = frame["customerID"].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("customerID must be present and unique")
    if not frame["Churn"].isin(TARGET_MAP).all():
        raise ValueError("Churn must contain only Yes or No")
    for col in NUMERIC_FEATURES:
        values = frame[col].astype("string").str.strip().replace("", pd.NA)
        numeric = pd.to_numeric(values, errors="coerce")
        if (values.notna() & numeric.isna()).any():
            raise ValueError(f"Non-numeric values in {col}")
        if col != "TotalCharges" and numeric.isna().any():
            raise ValueError(f"Missing values in {col}")
    if not pd.to_numeric(frame["SeniorCitizen"]).isin([0, 1]).all():
        raise ValueError("SeniorCitizen must be 0 or 1")
