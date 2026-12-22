"""Checks for deterministic splitting and leakage-safe preprocessing."""

import pandas as pd
import pytest

from src.data.load_data import load_dataset
from src.data.preprocessing import make_xy, split_dataset
from src.data.validation import validate_dataset
from src.features.build_features import build_preprocessor


@pytest.fixture(scope="module")
def dataset():
    return load_dataset()


def test_split_is_reproducible_and_disjoint(dataset):
    train, test = split_dataset(dataset)
    repeat, _ = split_dataset(dataset)
    assert train.equals(repeat)
    assert set(train.customerID).isdisjoint(test.customerID)
    assert len(train) + len(test) == len(dataset)
    assert abs(train.Churn.eq("Yes").mean() - dataset.Churn.eq("Yes").mean()) < 0.01
    assert abs(test.Churn.eq("Yes").mean() - dataset.Churn.eq("Yes").mean()) < 0.01


def test_pipeline_handles_unseen_categories_and_missing_charges(dataset):
    train, test = split_dataset(dataset)
    x_train, y_train = make_xy(train)
    x_test, _ = make_xy(test)
    assert "customerID" not in x_train and "Churn" not in x_train
    assert set(y_train.unique()) == {0, 1}
    transformer = build_preprocessor()
    transformed = transformer.fit_transform(x_train)
    sample = x_test.iloc[:2].copy()
    sample.loc[:, "Contract"] = "Unseen contract"
    sample.loc[:, "TotalCharges"] = " "
    result = transformer.transform(sample)
    assert result.shape == (2, transformed.shape[1])
    assert pd.notna(result).all()
    assert len(transformer.get_feature_names_out()) == transformed.shape[1]


def test_validation_rejects_invalid_target_and_numbers(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Churn"):
        validate_dataset(invalid)
    invalid = dataset.copy()
    invalid.loc[0, "TotalCharges"] = "invalid"
    with pytest.raises(ValueError, match="Non-numeric"):
        validate_dataset(invalid)
