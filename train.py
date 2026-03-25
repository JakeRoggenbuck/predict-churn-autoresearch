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
    tenure       = X[:, idx["tenure"]]
    monthly      = X[:, idx["MonthlyCharges"]]
    total        = X[:, idx["TotalCharges"]]
    internet     = X[:, idx["InternetService"]]   # encoded int
    phone        = X[:, idx["PhoneService"]]       # encoded int

    new_feats = np.column_stack([
        total / (tenure + 1),                      # avg monthly spend
        monthly * tenure - total,                  # billing discrepancy
        (tenure <= 6).astype(np.float32),          # new customer flag
        (tenure >= 48).astype(np.float32),         # loyal customer flag
    ])
    return np.concatenate([X, new_feats], axis=1)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly)
# ---------------------------------------------------------------------------

LGBM_PARAMS = dict(
    objective         = "binary",
    metric            = "auc",
    n_estimators      = 10_000,     # large — early stopping determines actual count
    learning_rate     = 0.02,
    max_depth         = 6,
    num_leaves        = 127,
    min_child_samples = 20,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    random_state      = 42,
    n_jobs            = -1,
    verbose           = -1,
)

EARLY_STOPPING_ROUNDS = 50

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

model = lgb.LGBMClassifier(**LGBM_PARAMS)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[
        lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False),
        lgb.log_evaluation(period=200),
    ],
)

training_seconds = time.time() - t_start_training

# ---------------------------------------------------------------------------
# Evaluate and generate submission
# ---------------------------------------------------------------------------

val_auc = evaluate_auc(model, X_val, y_val)
make_submission(model, X_test, test_ids)

# ---------------------------------------------------------------------------
# Summary (grep-friendly output)
# ---------------------------------------------------------------------------

t_end = time.time()
print("---")
print(f"val_auc:          {val_auc:.6f}")
print(f"best_iteration:   {model.best_iteration_}")
print(f"training_seconds: {training_seconds:.1f}")
print(f"total_seconds:    {t_end - t_start:.1f}")
print(f"num_features:     {X_train.shape[1]}")
