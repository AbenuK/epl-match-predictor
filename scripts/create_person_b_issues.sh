#!/usr/bin/env bash
# Creates one GitHub Issue per week for Person B's checklist.
# Needs the GitHub CLI (https://cli.github.com) and `gh auth login` done once.
# Run from inside the repo:  bash scripts/create_person_b_issues.sh
set -euo pipefail

gh label create "person-b" --color 3b6fd4 --description "Modeling & evaluation" 2>/dev/null || true

gh issue create --label person-b --title "Person B · Week 1: Setup and baselines" --body "$(cat <<'EOF'
- [ ] Create the repo structure (data/, notebooks/, src/, tests/, app/)
- [ ] Evaluation script: accuracy, log loss, Brier score
- [ ] Baseline 1: always predict home win
- [ ] Baseline 2: bookmaker odds converted to probabilities
- [ ] Test everything on dummy data in the agreed schema
EOF
)"

gh issue create --label person-b --title "Person B · Week 2: Individual models" --body "$(cat <<'EOF'
- [ ] Logistic Regression
- [ ] Random Forest (bagging)
- [ ] XGBoost (boosting)
- [ ] Compare each model against both baselines
EOF
)"

gh issue create --label person-b --title "Person B · Week 3: Ensemble and tuning" --body "$(cat <<'EOF'
- [ ] Voting ensemble of all three models (hard and soft voting)
- [ ] Hyperparameter tuning with time-series cross-validation
- [ ] Probability calibration and calibration plot
- [ ] Hand off the trained model file to Person A
EOF
)"

gh issue create --label person-b --title "Person B · Week 4: Explain the results" --body "$(cat <<'EOF'
- [ ] SHAP feature importance charts
- [ ] Confusion matrix and model comparison charts
- [ ] Write up results and limitations for the README
EOF
)"

echo "Created 4 issues. Add them to your Projects board on GitHub."
