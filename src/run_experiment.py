"""Train every model, compare against both baselines, save a results table and chart.

Usage:
    python -m src.run_experiment                                   # dummy data
    python -m src.run_experiment --data data/processed/features.csv # Person A's real file
    python -m src.run_experiment --baselines-only                   # Week 1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.baselines import HomeWinBaseline, bookmaker_margin, bookmaker_proba
from src.evaluate import compare, evaluate
from src.models import get_models
from src.schema import load_features
from src.split import time_split, xy

REPORTS = Path("reports")


def plot_results(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    order = table.sort_values("accuracy").index
    colours = ["#9aa0a6" if ("baseline" in n.lower()) else "#3b6fd4" for n in order]

    axes[0].barh(order, table.loc[order, "accuracy"], color=colours)
    axes[0].set_xlabel("Accuracy (higher is better)")
    axes[0].set_xlim(0, max(0.7, table["accuracy"].max() + 0.05))

    order_ll = table.sort_values("log_loss", ascending=False).index
    colours_ll = ["#9aa0a6" if ("baseline" in n.lower()) else "#3b6fd4" for n in order_ll]
    axes[1].barh(order_ll, table.loc[order_ll, "log_loss"], color=colours_ll)
    axes[1].set_xlabel("Log loss (lower is better)")
    axes[1].set_xlim(table["log_loss"].min() - 0.05, table["log_loss"].max() + 0.02)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Models vs baselines on the held-out season (grey = baseline)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/features_dummy.csv")
    parser.add_argument("--test-season", default=None)
    parser.add_argument("--baselines-only", action="store_true")
    args = parser.parse_args()

    df = load_features(args.data)
    train, test = time_split(df, args.test_season)
    X_train, y_train = xy(train)
    X_test, y_test = xy(test)
    print(f"Train: {len(train)} matches ({train['season'].min()} to {train['season'].max()})")
    print(f"Test:  {len(test)} matches ({test['season'].iloc[0]})")
    print(f"Bookmaker margin in test set: {bookmaker_margin(test):.1%}\n")

    results = {}
    home = HomeWinBaseline().fit(y_train)
    results["Baseline: always home win"] = evaluate(y_test, home.predict_proba(len(test)))
    results["Baseline: bookmaker odds"] = evaluate(y_test, bookmaker_proba(test))

    if not args.baselines_only:
        for name, model in get_models().items():
            model.fit(X_train, y_train)
            results[name] = evaluate(y_test, model.predict_proba(X_test))
            print(f"  trained {name}")

    table = compare(results)
    print("\n", table.to_string(), sep="")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    # Baselines-only runs get their own files so they never overwrite the full comparison
    suffix = "_baselines" if args.baselines_only else ""
    csv_path = REPORTS / f"results{suffix}.csv"
    fig_path = REPORTS / "figures" / f"model_comparison{suffix}.png"
    table.to_csv(csv_path)
    plot_results(table, fig_path)
    print(f"\nSaved {csv_path} and {fig_path}")


if __name__ == "__main__":
    main()
