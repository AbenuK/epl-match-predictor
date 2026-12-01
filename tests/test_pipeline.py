"""Run with:  pytest"""

import numpy as np
import pandas as pd
import pytest

from src.baselines import HomeWinBaseline, bookmaker_margin, bookmaker_proba
from src.evaluate import brier_score, evaluate
from src.make_dummy_data import generate
from src.schema import ALL_COLUMNS, validate
from src.split import time_split, xy


@pytest.fixture(scope="module")
def df():
    return generate(n_seasons=3, seed=0)


# ---------- schema ----------

def test_dummy_data_matches_schema(df):
    assert list(df.columns) == ALL_COLUMNS
    validate(df)  # raises if anything is wrong


def test_validate_rejects_missing_column(df):
    with pytest.raises(ValueError, match="missing columns"):
        validate(df.drop(columns=["home_elo"]))


def test_validate_rejects_bad_result(df):
    bad = df.copy()
    bad.loc[0, "result"] = "X"
    with pytest.raises(ValueError, match="Unexpected values"):
        validate(bad)


# ---------- split: no future data in training ----------

def test_time_split_has_no_overlap(df):
    train, test = time_split(df)
    assert train["date"].max() < test["date"].min()
    assert test["season"].nunique() == 1
    assert len(train) + len(test) == len(df)


def test_labels_are_h_d_a_as_0_1_2(df):
    _, y = xy(df)
    expected = df["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    assert np.array_equal(y, expected)


# ---------- metrics ----------

def test_perfect_predictions():
    y = np.array([0, 1, 2])
    m = evaluate(y, np.eye(3)[y] * 0.999 + 0.000333)
    assert m["accuracy"] == 1.0
    assert m["brier"] < 0.001


def test_uniform_brier_is_two_thirds():
    y = np.array([0, 1, 2, 0])
    assert brier_score(y, np.full((4, 3), 1 / 3)) == pytest.approx(2 / 3)


def test_evaluate_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        evaluate(np.array([0]), np.array([[0.5, 0.5, 0.5]]))


# ---------- baselines ----------

def test_home_baseline_uses_training_frequencies():
    y = np.array([0, 0, 0, 1, 2])  # 60% H, 20% D, 20% A
    proba = HomeWinBaseline().fit(y).predict_proba(2)
    assert np.allclose(proba, [[0.6, 0.2, 0.2]] * 2)


def test_bookmaker_proba_removes_margin():
    odds = pd.DataFrame({"odds_home": [2.0], "odds_draw": [3.4], "odds_away": [3.8]})
    proba = bookmaker_proba(odds)
    assert proba.sum() == pytest.approx(1.0)
    assert proba[0, 0] > proba[0, 2]  # favourite has the highest probability


def test_home_baseline_favours_home_win_on_dummy_data(df):
    train, test = time_split(df)
    proba = HomeWinBaseline().fit(xy(train)[1]).predict_proba(len(test))
    assert (proba.argmax(axis=1) == 0).all()  # H=0 is always the pick


def test_bookmaker_margin_matches_dummy_data(df):
    assert bookmaker_margin(df) == pytest.approx(0.05, abs=0.01)


def test_bookmaker_proba_rejects_missing_odds():
    odds = pd.DataFrame({"odds_home": [2.0, None], "odds_draw": [3.4, 3.4], "odds_away": [3.8, 3.8]})
    with pytest.raises(ValueError, match="missing odds"):
        bookmaker_proba(odds)


def test_bookmaker_proba_rejects_non_decimal_odds():
    odds = pd.DataFrame({"odds_home": [-150.0], "odds_draw": [3.4], "odds_away": [3.8]})
    with pytest.raises(ValueError, match="greater than 1"):
        bookmaker_proba(odds)


def test_evaluate_rejects_nan_probabilities():
    with pytest.raises(ValueError, match="NaN"):
        evaluate(np.array([0]), np.array([[np.nan, 0.5, 0.5]]))
