"""Model definitions (Week 2 starter). Hyperparameters are sensible defaults, not tuned yet.

All models take the FEATURE_COLUMNS matrix and integer labels (H=0, D=1, A=2),
and expose predict_proba with columns in H, D, A order.
"""

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42


def logistic_regression():
    # Scaling matters for LR because Elo (~1500) and form (~1.5) are on very different scales
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))


def random_forest():
    # Bagging: many deep-ish trees on bootstrap samples, averaged
    return RandomForestClassifier(
        n_estimators=400, max_depth=6, min_samples_leaf=20,
        n_jobs=-1, random_state=RANDOM_STATE,
    )


def xgboost():
    # Boosting: shallow trees added one at a time, each fixing the last one's errors.
    # Tuned with src/tune_xgboost.py (time-series CV on training seasons only).
    # The untuned version (depth 3, no regularisation) overfit and lost to the home-win
    # baseline; depth-2 trees, a strong L2 penalty (reg_lambda) and gamma fix that.
    return XGBClassifier(
        n_estimators=393, max_depth=2, learning_rate=0.0417,
        subsample=0.606, colsample_bytree=0.92,
        min_child_weight=1.25, reg_lambda=46.2, gamma=1.8,
        objective="multi:softprob", eval_metric="mlogloss",
        random_state=RANDOM_STATE,
    )


def voting_ensemble(voting: str = "soft"):
    """Week 3: combine all three. 'soft' averages probabilities, 'hard' takes a majority vote.
    Note: hard voting has no predict_proba, so it can only be scored on accuracy."""
    return VotingClassifier(
        estimators=[("lr", logistic_regression()), ("rf", random_forest()), ("xgb", xgboost())],
        voting=voting,
    )


def get_models() -> dict:
    return {
        "Logistic Regression": logistic_regression(),
        "Random Forest": random_forest(),
        "XGBoost": xgboost(),
        "Voting (soft)": voting_ensemble("soft"),
    }
