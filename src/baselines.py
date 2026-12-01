"""The two baselines every model must be compared against.

1. Home-win baseline: always picks a home win. Its probabilities are the
   H/D/A frequencies in the training data, so log loss and Brier can be computed.
2. Bookmaker baseline: the bookmaker's odds turned into probabilities.
   This is the hard one. Getting close to it is a good result.
"""

import numpy as np
import pandas as pd

from src.schema import ODDS_COLUMNS


class HomeWinBaseline:
    """Predicts training-set outcome frequencies for every match (argmax is a home win)."""

    def fit(self, y: np.ndarray):
        counts = np.bincount(y, minlength=3)
        self.class_freq_ = counts / counts.sum()
        return self

    def predict_proba(self, n_matches: int) -> np.ndarray:
        return np.tile(self.class_freq_, (n_matches, 1))


def bookmaker_proba(df: pd.DataFrame) -> np.ndarray:
    """Convert decimal odds to probabilities and remove the bookmaker's margin.

    Implied probability = 1 / odds. The three add up to more than 1 (the margin),
    so each row is divided by its total (simple normalisation).
    """
    implied = 1 / df[ODDS_COLUMNS].to_numpy(dtype=float)
    return implied / implied.sum(axis=1, keepdims=True)


def bookmaker_margin(df: pd.DataFrame) -> float:
    """Average overround, e.g. 0.05 means the bookmaker builds in about 5%."""
    implied = 1 / df[ODDS_COLUMNS].to_numpy(dtype=float)
    return float(implied.sum(axis=1).mean() - 1)
