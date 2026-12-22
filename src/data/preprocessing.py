"""Create reproducible stratified splits and prepare model inputs."""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load_data import load_dataset
from src.data.validation import FEATURES, TARGET_MAP, validate_dataset
from src.utils.config import PROJECT_ROOT, load_config

logger = logging.getLogger(__name__)


def split_dataset(
    frame: pd.DataFrame, *, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by target, retaining IDs for auditing."""
    validate_dataset(frame)
    train, test = train_test_split(
        frame, test_size=test_size, random_state=random_state, stratify=frame["Churn"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def make_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors and binary target, excluding customer identifiers."""
    validate_dataset(frame)
    return frame.loc[:, list(FEATURES)].copy(), frame["Churn"].map(TARGET_MAP).astype(int)


def main() -> None:
    """Write raw-feature splits for subsequent training and evaluation."""
    config = load_config()
    train, test = split_dataset(load_dataset(), **config["split"])
    output = PROJECT_ROOT / config["data"]["splits_dir"]
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("test", test)):
        frame.to_csv(output / f"{name}.csv", index=False)
        logger.info("Wrote %s rows to %s", len(frame), output / f"{name}.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
