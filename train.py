"""
Autoresearch training script — Customer Churn (Kaggle Playground S6E3).
Single-file, no CLI flags. Edit hyperparameters and model directly.
Usage: uv run train.py
"""

import time
import numpy as np
import lightgbm as lgb

from prepare import load_data, evaluate_auc, make_submission


def add_features(X, feature_names):
    """Add engineered features on top of the base feature matrix."""
    idx = {name: i for i, name in enumerate(feature_names)}
    tenure   = X[:, idx["tenure"]]
    monthly  = X[:, idx["MonthlyCharges"]]
    total    = X[:, idx["TotalCharges"]]
    contract = X[:, idx["Contract"]]   # 0=Month-to-month, 1=One year, 2=Two year

    new_feats = np.column_stack([
        total / (tenure + 1),                      # avg monthly spend
        monthly * tenure - total,                  # billing discrepancy
        (tenure <= 6).astype(np.float32),          # new customer flag
        (tenure >= 48).astype(np.float32),         # loyal customer flag
        contract * tenure,                         # long contract + long tenure = very stable
        monthly / (contract + 1),                  # cost penalty per contract tier
        ((contract == 0) & (tenure <= 12)).astype(np.float32),  # high-risk: MTM + new
    ])
    return np.concatenate([X, new_feats], axis=1)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly)
# ---------------------------------------------------------------------------

LGBM_PARAMS = dict(
    objective         = "binary",
    metric            = "auc",
    n_estimators      = 10_000,
    learning_rate     = 0.02,
    max_depth         = 6,
    num_leaves        = 255,
    min_child_samples = 40,
    subsample         = 0.8,
    colsample_bytree  = 0.7,
    reg_alpha         = 0.1,
    reg_lambda        = 2.0,
    n_jobs            = -1,
    verbose           = -1,
)

EARLY_STOPPING_ROUNDS = 50
SEEDS = [42, 7, 13, 99, 2025, 123, 456]   # ensemble over these random seeds

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

t_start = time.time()

print("Loading data...")
X_train, y_train, X_val, y_val, X_test, test_ids, feature_names = load_data()
X_train = add_features(X_train, feature_names)
X_val   = add_features(X_val,   feature_names)
X_test  = add_features(X_test,  feature_names)
print(f"  train: {X_train.shape}  val: {X_val.shape}  test: {X_test.shape}")

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

t_start_training = time.time()

val_probas  = np.zeros(len(y_val),  dtype=np.float64)
test_probas = np.zeros(len(X_test), dtype=np.float64)
best_iters  = []

for seed in SEEDS:
    print(f"Training seed {seed}...")
    m = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed)
    m.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=500),
        ],
    )
    val_probas  += m.predict_proba(X_val)[:, 1]
    test_probas += m.predict_proba(X_test)[:, 1]
    best_iters.append(m.best_iteration_)

val_probas  /= len(SEEDS)
test_probas /= len(SEEDS)

training_seconds = time.time() - t_start_training

# ---------------------------------------------------------------------------
# Evaluate and generate submission using ensemble probabilities
# ---------------------------------------------------------------------------

from sklearn.metrics import roc_auc_score
import pandas as pd

val_auc = roc_auc_score(y_val, val_probas)

preds = (test_probas >= 0.5).astype(int)
pd.DataFrame({"id": test_ids, "Churn": preds}).to_csv("submission.csv", index=False)
print(f"Submission saved to submission.csv ({len(test_ids):,} rows)")

# ---------------------------------------------------------------------------
# Summary (grep-friendly output)
# ---------------------------------------------------------------------------

t_end = time.time()
print("---")
print(f"val_auc:          {val_auc:.6f}")
print(f"best_iterations:  {best_iters}")
print(f"training_seconds: {training_seconds:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"num_features:     {X_train.shape[1]}")
print(f"num_seeds:        {len(SEEDS)}")
