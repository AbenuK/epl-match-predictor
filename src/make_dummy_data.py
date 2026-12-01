"""Generate a realistic dummy features file in the agreed schema.

Person B uses this until Person A delivers the real features file.
It simulates seasons of matches from hidden team strengths, then builds
rolling pre-match features from match history, the same way the real
pipeline will. No real teams or results are used.

Usage:
    python -m src.make_dummy_data                # writes data/processed/features_dummy.csv
    python -m src.make_dummy_data --seasons 6 --seed 1
"""

import argparse
from collections import deque
from math import exp, factorial

import numpy as np
import pandas as pd

from src.schema import ALL_COLUMNS, validate

N_TEAMS = 20
HOME_ADVANTAGE = 0.25      # log-scale boost to home scoring rate
BASE_RATE = 0.30           # log of average goals per team per match (~1.35)
BOOKMAKER_MARGIN = 0.05    # ~5% overround, typical for Premier League odds
WINDOW = 5                 # rolling window (matches)
ELO_K = 20


def round_robin(teams):
    """Double round robin with the circle method: 38 rounds of 10 matches."""
    teams = list(teams)
    n = len(teams)
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = teams[i], teams[n - 1 - i]
            pairs.append((a, b) if r % 2 == 0 else (b, a))
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    second_half = [[(b, a) for a, b in rnd] for rnd in rounds]
    return rounds + second_half


def poisson_pmf(k, lam):
    return exp(-lam) * lam**k / factorial(k)


def outcome_probs(lam_h, lam_a, max_goals=10):
    """P(home win), P(draw), P(away win) for two independent Poisson scorelines."""
    ph = np.array([poisson_pmf(k, lam_h) for k in range(max_goals + 1)])
    pa = np.array([poisson_pmf(k, lam_a) for k in range(max_goals + 1)])
    grid = np.outer(ph, pa)
    p_home = np.tril(grid, -1).sum()
    p_draw = np.trace(grid)
    p_away = np.triu(grid, 1).sum()
    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total


def mean_or(values, default):
    return float(np.mean(values)) if values else default


def generate(n_seasons=5, first_season=2019, seed=42):
    rng = np.random.default_rng(seed)
    teams = [f"Team {chr(65 + i)}" for i in range(N_TEAMS)]  # Team A ... Team T

    attack = dict(zip(teams, rng.normal(0, 0.25, N_TEAMS)))
    defence = dict(zip(teams, rng.normal(0, 0.25, N_TEAMS)))
    elo = {t: 1500.0 for t in teams}

    # Rolling history per team: (points, goals for, goals against, shots, shots on target)
    history = {t: deque(maxlen=WINDOW) for t in teams}
    home_pts = {t: deque(maxlen=WINDOW) for t in teams}
    away_pts = {t: deque(maxlen=WINDOW) for t in teams}

    rows = []
    for s in range(n_seasons):
        season_label = f"{first_season + s}-{str(first_season + s + 1)[-2:]}"
        start = pd.Timestamp(f"{first_season + s}-08-10")

        # Team strengths drift a little between seasons
        for t in teams:
            attack[t] = 0.8 * attack[t] + rng.normal(0, 0.12)
            defence[t] = 0.8 * defence[t] + rng.normal(0, 0.12)

        for r, fixtures in enumerate(round_robin(rng.permutation(teams))):
            match_date = start + pd.Timedelta(weeks=r)
            for home, away in fixtures:
                # ---- 1. Pre-match features (only past matches) ----
                h_hist, a_hist = list(history[home]), list(history[away])
                feats = {
                    "home_form_pts5": mean_or([m[0] for m in h_hist], 1.37),
                    "away_form_pts5": mean_or([m[0] for m in a_hist], 1.37),
                    "home_gf5": mean_or([m[1] for m in h_hist], 1.4),
                    "home_ga5": mean_or([m[2] for m in h_hist], 1.4),
                    "away_gf5": mean_or([m[1] for m in a_hist], 1.4),
                    "away_ga5": mean_or([m[2] for m in a_hist], 1.4),
                    "home_shots5": mean_or([m[3] for m in h_hist], 12.5),
                    "away_shots5": mean_or([m[3] for m in a_hist], 12.5),
                    "home_sot5": mean_or([m[4] for m in h_hist], 4.3),
                    "away_sot5": mean_or([m[4] for m in a_hist], 4.3),
                    "home_gd5": mean_or([m[1] - m[2] for m in h_hist], 0.0),
                    "away_gd5": mean_or([m[1] - m[2] for m in a_hist], 0.0),
                    "home_home_pts5": mean_or(list(home_pts[home]), 1.6),
                    "away_away_pts5": mean_or(list(away_pts[away]), 1.1),
                    "home_elo": elo[home],
                    "away_elo": elo[away],
                    "elo_diff": elo[home] - elo[away],
                }
                enough_history = len(h_hist) == WINDOW and len(a_hist) == WINDOW

                # ---- 2. Simulate the match from hidden strengths ----
                lam_h = exp(BASE_RATE + HOME_ADVANTAGE + attack[home] - defence[away])
                lam_a = exp(BASE_RATE + attack[away] - defence[home])
                gh, ga = rng.poisson(lam_h), rng.poisson(lam_a)
                sh_h = max(gh, rng.poisson(9 * lam_h))
                sh_a = max(ga, rng.poisson(9 * lam_a))
                sot_h = max(gh, rng.binomial(sh_h, 0.35))
                sot_a = max(ga, rng.binomial(sh_a, 0.35))
                result = "H" if gh > ga else "A" if ga > gh else "D"

                # ---- 3. Bookmaker odds: noisy true probabilities + margin ----
                p = np.array(outcome_probs(lam_h, lam_a))
                p = np.clip(p * np.exp(rng.normal(0, 0.05, 3)), 0.01, None)
                p = p / p.sum() * (1 + BOOKMAKER_MARGIN)
                odds = np.round(1 / p, 2)

                if enough_history:
                    rows.append({
                        "date": match_date, "season": season_label,
                        "home_team": home, "away_team": away,
                        **feats,
                        "odds_home": odds[0], "odds_draw": odds[1], "odds_away": odds[2],
                        "result": result,
                    })

                # ---- 4. Update history AFTER the match ----
                pts_h = 3 if result == "H" else 1 if result == "D" else 0
                pts_a = 3 if result == "A" else 1 if result == "D" else 0
                history[home].append((pts_h, gh, ga, sh_h, sot_h))
                history[away].append((pts_a, ga, gh, sh_a, sot_a))
                home_pts[home].append(pts_h)
                away_pts[away].append(pts_a)

                expected_h = 1 / (1 + 10 ** ((elo[away] - elo[home] - 60) / 400))
                score_h = {"H": 1.0, "D": 0.5, "A": 0.0}[result]
                elo[home] += ELO_K * (score_h - expected_h)
                elo[away] -= ELO_K * (score_h - expected_h)

    df = pd.DataFrame(rows)[ALL_COLUMNS]
    feature_cols = [c for c in df.columns if c.endswith(("5", "elo", "diff"))]
    df[feature_cols] = df[feature_cols].round(3)
    validate(df)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/processed/features_dummy.csv")
    args = parser.parse_args()

    df = generate(n_seasons=args.seasons, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} matches across {df['season'].nunique()} seasons to {args.out}")
    print("Result split:", df["result"].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
