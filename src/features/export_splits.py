"""Export engineered copies of the existing train and test splits."""

import pandas as pd

from src.data.validation import validate_dataset
from src.features.build_features import add_engineered_features
from src.utils.config import PROJECT_ROOT, load_config


def main() -> None:
    """Preserve the existing split membership and write separate CSV files."""
    directory = PROJECT_ROOT / load_config()["data"]["splits_dir"]
    train = pd.read_csv(directory / "train.csv")
    test = pd.read_csv(directory / "test.csv")
    for frame in (train, test):
        validate_dataset(frame)
    if not set(train["customerID"]).isdisjoint(test["customerID"]):
        raise ValueError("Train and test customer IDs overlap")
    for name, frame in (("train_engineered.csv", train), ("test_engineered.csv", test)):
        output = add_engineered_features(frame)
        output.to_csv(directory / name, index=False)
        print(f"Wrote {len(output)} rows to {directory / name}")


if __name__ == "__main__":
    main()
