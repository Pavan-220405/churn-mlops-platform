"""Verify deterministic feature engineering and pipeline compatibility."""

import pandas as pd

from src.data.load_data import load_dataset
from src.data.preprocessing import make_xy, split_dataset
from src.features.build_features import add_engineered_features, build_preprocessor


def test_engineered_features_are_row_local():
    data = load_dataset().iloc[:20].copy()
    result = add_engineered_features(data)
    without_target = add_engineered_features(data.drop(columns=["Churn", "customerID"]))
    for col in ["tenure_band", "service_count", "support_count", "is_monthly_contract"]:
        pd.testing.assert_series_equal(result[col], without_target[col])
    assert result.service_count.between(0, 8).all()
    assert result.support_count.between(0, 2).all()
    assert result.is_monthly_contract.isin([0, 1]).all()
    assert "tenure_band" not in data


def test_engineered_pipeline_accepts_unseen_rows():
    train, test = split_dataset(load_dataset())
    x_train, _ = make_xy(train)
    x_test, _ = make_xy(test)
    pipeline = build_preprocessor(engineered=True)
    transformed = pipeline.fit_transform(x_train)
    sample = pipeline.transform(x_test.iloc[:3])
    assert sample.shape == (3, transformed.shape[1])
    assert pd.notna(sample).all()
