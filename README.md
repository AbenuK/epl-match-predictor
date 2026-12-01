# EPL Match Outcome Predictor

Predicts Premier League match results (home win / draw / away win) from pre-match team form, shots and Elo ratings, using Logistic Regression, Random Forest, XGBoost and a voting ensemble. Every model is compared against two baselines: always predicting a home win, and the bookmaker's odds.

| Role | Owner |
| --- | --- |
| Data & features (Person A) | [Name] |
| Modeling & evaluation (Person B) | [Name] |

> **Status:** the pipeline runs end to end on *dummy data* until the real features file is ready. Results below are placeholders.

---

## Setup (once)

Requires Python 3.10 or newer.

```bash
# 1. Get the code
git clone https://github.com/<your-username>/epl-match-predictor.git
cd epl-match-predictor

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install packages
pip install -r requirements.txt

# 4. Check everything works
pytest
```

macOS only: if XGBoost fails to import with a `libomp` error, run `brew install libomp`.

## Run it

```bash
# Make the dummy features file (until Person A delivers the real one)
python -m src.make_dummy_data

# Week 1: baselines only
python -m src.run_experiment --baselines-only

# All models vs baselines; saves reports/results.csv and reports/figures/model_comparison.png
python -m src.run_experiment

# Once the real file exists
python -m src.run_experiment --data data/processed/features.csv
```

## Project structure

```
epl-match-predictor/
├── data/
│   ├── raw/                 # Person A: downloaded CSVs (not committed)
│   └── processed/           # features file(s) in the agreed schema (not committed)
├── notebooks/               # EDA and experiments
├── src/
│   ├── schema.py            # THE CONTRACT: column names both people code against
│   ├── make_dummy_data.py   # realistic fake data in that schema
│   ├── split.py             # time-based train/test split + time-series CV
│   ├── evaluate.py          # accuracy, log loss, Brier score
│   ├── baselines.py         # home-win and bookmaker baselines
│   ├── models.py            # LR, Random Forest, XGBoost, voting ensemble
│   └── run_experiment.py    # trains everything and writes the results
├── tests/                   # pytest; runs on every push via GitHub Actions
├── app/                     # Person A: Streamlit app (Week 4)
├── models/                  # saved model files (not committed)
└── reports/                 # results table and figures
```

## Rules we agreed on

- **No future data.** Every feature uses only matches played before kickoff.
- **Time-based split.** Train on earlier seasons, test on the latest season. Never a random split.
- **Schema changes** (`src/schema.py`) need both people to approve the pull request.

## Results

*To be filled in once the real data is in.*

## Limitations

*To be written in Week 4.*
