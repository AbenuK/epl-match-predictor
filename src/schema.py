"""The features file schema: the contract between Person A and Person B.

Person A's pipeline must produce a file with exactly these columns.
Person B's code only reads columns listed here.
Change this file only after both people agree (see the team agreement).
"""

import pandas as pd

# Identifies each match
ID_COLUMNS = ["date", "season", "home_team", "away_team"]

# Pre-match features: every value must use ONLY matches played before kickoff
FEATURE_COLUMNS = [
    # Recent form: average over each team's last 5 matches
    "home_form_pts5",
    "away_form_pts5",
    "home_gf5",        # goals scored
    "home_ga5",        # goals conceded
    "away_gf5",
    "away_ga5",
    "home_shots5",
    "away_shots5",
    "home_sot5",       # shots on target
    "away_sot5",
    "home_gd5",        # goal difference
    "away_gd5",
    # Venue-specific form: home team's last 5 HOME games, away team's last 5 AWAY games
    "home_home_pts5",
    "away_away_pts5",
    # Team strength
    "home_elo",
    "away_elo",
    "elo_diff",        # home_elo - away_elo
]

# Bookmaker odds (decimal), used only for the bookmaker baseline, never as model features
ODDS_COLUMNS = ["odds_home", "odds_draw", "odds_away"]

TARGET_COLUMN = "result"
CLASSES = ["H", "D", "A"]  # home win, draw, away win (this order is used everywhere)

ALL_COLUMNS = ID_COLUMNS + FEATURE_COLUMNS + ODDS_COLUMNS + [TARGET_COLUMN]


def validate(df: pd.DataFrame) -> None:
    """Raise a clear error if a features file doesn't match the agreed schema."""
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Features file is missing columns: {missing}")

    bad_results = set(df[TARGET_COLUMN].unique()) - set(CLASSES)
    if bad_results:
        raise ValueError(f"Unexpected values in '{TARGET_COLUMN}': {bad_results}")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise TypeError("'date' must be a datetime column (use pd.to_datetime)")

    nulls = df[FEATURE_COLUMNS].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        raise ValueError(f"Feature columns contain missing values:\n{nulls}")


def load_features(path: str) -> pd.DataFrame:
    """Load a features CSV, parse dates, sort by date and validate it."""
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    validate(df)
    return df
