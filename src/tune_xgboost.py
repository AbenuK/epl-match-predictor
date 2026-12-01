"""Tune XGBoost with time-series cross-validation on the TRAINING seasons only.

Why XGBoost needed tuning: with ~1,500 training matches and very noisy outcomes,
the default (300 trees, depth 3) keeps fitting noise. Its validation log loss
gets worse the longer it trains, and it ends up below the home-win baseline.

What this script does:
1. Diagnostic: trains on all but the last training season, validates on that season,
   and plots train vs validation log loss after every boosting round (the overfitting picture).
2. Randomized search over the hyperparameters that control model complexity,
   scored by log loss with time_series_cv(). The test season is never seen here.
3. Fits the best settings on all training seasons and scores the test season ONCE.

Usage:
    python -m src.tune_xgboost
    python -m src.tune_xgboost --n-iter 100 --data data/processed/features.csv
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

from src.baselines import HomeWinBaseline
from src.evaluate import evaluate
from src.models import RANDOM_STATE
from src.schema import load_features
from src.split import time_series_cv, time_split, xy

REPORTS = Path("reports")

# The original Week 2 starter settings, kept here so the "before" picture is reproducible
UNTUNED = dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
               colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
               random_state=RANDOM_STATE)

# Every parameter here trades off fitting the data vs fitting the noise
SEARCH_SPACE = {
    "max_depth": randint(1, 5),                 # 1-4: how many features a single tree can combine
    "n_estimators": randint(50, 600),           # number of boosting rounds (trees)
    "learning_rate": loguniform(0.005, 0.1),    # how much each tree is allowed to change predictions
    "min_child_weight": loguniform(1, 50),      # minimum data in a leaf: higher = fewer, safer splits
    "subsample": uniform(0.5, 0.5),             # 0.5-1.0 of matches sampled per tree
    "colsample_bytree": uniform(0.4, 0.6),      # 0.4-1.0 of features sampled per tree
    "reg_lambda": loguniform(1, 100),           # L2 penalty on leaf values
    "gamma": uniform(0, 3),                     # minimum loss reduction needed to make a split
}


def overfitting_curve(train: pd.DataFrame, path: Path) -> None:
    """Untuned model: log loss per boosting round on its own training data vs an unseen season."""
    last = sorted(train["season"].unique())[-1]
    fit_df, val_df = train[train["season"] < last], train[train["season"] == last]
    (X_fit, y_fit), (X_val, y_val) = xy(fit_df), xy(val_df)

    model = XGBClassifier(**UNTUNED)
    model.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
    hist = model.evals_result()
    train_ll, val_ll = hist["validation_0"]["mlogloss"], hist["validation_1"]["mlogloss"]
    best_round = int(pd.Series(val_ll).idxmin()) + 1

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(train_ll) + 1), train_ll, label="training seasons", color="#9aa0a6")
    ax.plot(range(1, len(val_ll) + 1), val_ll, label=f"unseen season ({last})", color="#3b6fd4")
    ax.axvline(best_round, ls="--", color="#d93025", lw=1)
    ax.annotate(f"validation best at round {best_round}", (best_round, max(val_ll)),
                xytext=(6, 0), textcoords="offset points", color="#d93025", fontsize=9)
    ax.set_xlabel("Boosting round (number of trees)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Untuned XGBoost: training loss keeps falling, unseen-season loss does not")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Overfitting check: validation log loss best at round {best_round} "
          f"({min(val_ll):.4f}), at round {len(val_ll)} it is {val_ll[-1]:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/features_dummy.csv")
    parser.add_argument("--test-season", default=None)
    parser.add_argument("--n-iter", type=int, default=60, help="random settings to try")
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()

    df = load_features(args.data)
    train, test = time_split(df, args.test_season)
    X_train, y_train = xy(train)
    X_test, y_test = xy(test)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)

    overfitting_curve(train, REPORTS / "figures" / "xgb_overfitting.png")

    base = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                         random_state=RANDOM_STATE, n_jobs=1)
    search = RandomizedSearchCV(
        base, SEARCH_SPACE, n_iter=args.n_iter,
        scoring="neg_log_loss",              # sklearn maximises, so log loss is negated
        cv=time_series_cv(args.cv_splits),   # past -> future folds, never random
        random_state=RANDOM_STATE, n_jobs=-1, refit=True,
    )
    print(f"\nSearching {args.n_iter} settings x {args.cv_splits} time-series folds "
          f"on {len(train)} training matches...")
    search.fit(X_train, y_train)

    cv = pd.DataFrame(search.cv_results_)
    cv["cv_log_loss"] = -cv["mean_test_score"]
    cols = [c for c in cv.columns if c.startswith("param_")] + ["cv_log_loss", "std_test_score"]
    cv = cv.sort_values("cv_log_loss")[cols]
    cv.columns = [c.removeprefix("param_") for c in cv.columns]
    cv.to_csv(REPORTS / "xgb_tuning.csv", index=False)

    # Reference points scored with the SAME folds, so the comparison is fair
    home_cv, default_cv = [], []
    for fit_idx, val_idx in time_series_cv(args.cv_splits).split(X_train):
        y_fit, y_val = y_train[fit_idx], y_train[val_idx]
        home = HomeWinBaseline().fit(y_fit).predict_proba(len(val_idx))
        home_cv.append(evaluate(y_val, home)["log_loss"])
        default = XGBClassifier(**UNTUNED).fit(X_train.iloc[fit_idx], y_fit)
        default_cv.append(evaluate(y_val, default.predict_proba(X_train.iloc[val_idx]))["log_loss"])

    print("\nCross-validated log loss on training seasons (lower is better):")
    print(f"  home-win baseline   {pd.Series(home_cv).mean():.4f}")
    print(f"  XGBoost (default)   {pd.Series(default_cv).mean():.4f}")
    print(f"  XGBoost (tuned)     {-search.best_score_:.4f}")

    print("\nBest settings:")
    for k, v in sorted(search.best_params_.items()):
        print(f"  {k:18s} {round(v, 4) if isinstance(v, float) else v}")

    # The one and only look at the test season
    test_metrics = evaluate(y_test, search.best_estimator_.predict_proba(X_test))
    print(f"\nTest season {test['season'].iloc[0]} (scored once): "
          + ", ".join(f"{k} {v:.4f}" for k, v in test_metrics.items()))
    print(f"\nSaved {REPORTS / 'xgb_tuning.csv'} and {REPORTS / 'figures' / 'xgb_overfitting.png'}")


if __name__ == "__main__":
    main()
