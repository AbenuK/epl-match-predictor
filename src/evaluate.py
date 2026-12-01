"""Evaluation metrics used to compare every model and baseline.

All probability arrays have shape (n_matches, 3) in the column order H, D, A.
Labels are integers: H=0, D=1, A=2.

- accuracy:  share of matches where the most likely outcome happened (higher is better)
- log_loss:  punishes confident wrong predictions hard (lower is better)
- brier:     mean squared error of the probabilities (lower is better)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multi-class Brier score: average over matches of the sum of squared errors across H/D/A.
    0 is perfect; always predicting 1/3 each scores about 0.667."""
    onehot = np.eye(proba.shape[1])[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def evaluate(y_true: np.ndarray, proba: np.ndarray) -> dict:
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != 3:
        raise ValueError(f"Expected probabilities of shape (n, 3), got {proba.shape}")
    if np.isnan(proba).any():
        raise ValueError(f"Probabilities contain NaN in {np.isnan(proba).any(axis=1).sum()} rows")
    if not np.allclose(proba.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Each row of probabilities must sum to 1")
    proba = proba / proba.sum(axis=1, keepdims=True)  # remove float32 rounding (XGBoost)

    return {
        "accuracy": accuracy_score(y_true, proba.argmax(axis=1)),
        "log_loss": log_loss(y_true, proba, labels=[0, 1, 2]),
        "brier": brier_score(y_true, proba),
        "draws_predicted": int((proba.argmax(axis=1) == 1).sum()),
    }


def compare(results: dict[str, dict]) -> pd.DataFrame:
    """Turn {name: metrics} into a table sorted by log loss (best first)."""
    table = pd.DataFrame(results).T
    table["draws_predicted"] = table["draws_predicted"].astype(int)
    return table.sort_values("log_loss").round(4)
