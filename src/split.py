"""Time-based train/test split, as agreed: earlier seasons train, latest season tests.

Never use a random split here. Random splits put future matches in the
training set, which leaks information and inflates the scores.
"""

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.schema import CLASSES, FEATURE_COLUMNS, TARGET_COLUMN

CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}  # H=0, D=1, A=2


def time_split(df: pd.DataFrame, test_season: str | None = None):
    """Split by season. Defaults to the latest season in the data as the test set."""
    seasons = sorted(df["season"].unique())
    test_season = test_season or seasons[-1]
    if test_season not in seasons:
        raise ValueError(f"Season {test_season!r} not in data: {seasons}")

    train = df[df["season"] < test_season].copy()
    test = df[df["season"] == test_season].copy()
    if train.empty:
        raise ValueError("No seasons before the test season to train on")
    assert train["date"].max() < test["date"].min(), "Training data overlaps the test period"
    return train, test


def xy(df: pd.DataFrame):
    """Feature matrix and integer labels (H=0, D=1, A=2)."""
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN].map(CLASS_TO_INT).to_numpy()


def time_series_cv(n_splits: int = 5) -> TimeSeriesSplit:
    """Cross-validation for tuning: each fold trains on the past, validates on what follows.
    Data must be sorted by date (load_features does this)."""
    return TimeSeriesSplit(n_splits=n_splits)
