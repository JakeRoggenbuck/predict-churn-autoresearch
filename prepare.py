"""
Data preparation and evaluation utilities for Customer Churn prediction.
Kaggle Playground Series S6E3: predict customer churn (binary classification).

This file is NOT modified by the agent. It provides:
- Constants (TIME_BUDGET, column names, paths)
- load_data(): loads, preprocesses, and splits train/val/test
- evaluate_auc(): ROC-AUC on validation set (the fixed metric)
- make_submission(): writes submission.csv

Usage:
    python prepare.py   # verify data loads correctly
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

DATA_DIR      = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV     = os.path.join(DATA_DIR, "train.csv")
TEST_CSV      = os.path.join(DATA_DIR, "test.csv")
TIME_BUDGET   = 300          # soft training time budget in seconds (5 minutes)
VAL_FRAC      = 0.2          # fraction of training data reserved for validation
RANDOM_STATE  = 42

TARGET_COL    = "Churn"
ID_COL        = "id"

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _preprocess(df, encoders=None, fit=False):
    """Encode categoricals, fix numeric types. Fits encoders if fit=True."""
    df = df.copy()

    # TotalCharges has occasional blank strings — coerce to float, fill with 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Encode target if present
    if TARGET_COL in df.columns:
        df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(int)

    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            df[col] = encoders[col].transform(df[col].astype(str))

    return df, encoders


# ---------------------------------------------------------------------------
# Data loading (imported by train.py)
# ---------------------------------------------------------------------------

def load_data():
    """
    Load and preprocess all data splits.

    Returns:
        X_train (np.ndarray):   training features, shape (N_train, n_features)
        y_train (np.ndarray):   training labels, shape (N_train,), int 0/1
        X_val   (np.ndarray):   validation features
        y_val   (np.ndarray):   validation labels
        X_test  (np.ndarray):   test features (no labels)
        test_ids (np.ndarray):  id column from test.csv, for submission
        feature_names (list):   ordered list of feature column names
    """
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    # Stratified split before any fitting to avoid leakage
    train_df, val_df = train_test_split(
        train_df, test_size=VAL_FRAC,
        random_state=RANDOM_STATE, stratify=train_df[TARGET_COL],
    )

    train_df, encoders = _preprocess(train_df, fit=True)
    val_df, _          = _preprocess(val_df,   encoders=encoders)
    test_df, _         = _preprocess(test_df,  encoders=encoders)

    X_train   = train_df[FEATURE_COLS].values.astype(np.float32)
    y_train   = train_df[TARGET_COL].values
    X_val     = val_df[FEATURE_COLS].values.astype(np.float32)
    y_val     = val_df[TARGET_COL].values
    X_test    = test_df[FEATURE_COLS].values.astype(np.float32)
    test_ids  = test_df[ID_COL].values

    return X_train, y_train, X_val, y_val, X_test, test_ids, FEATURE_COLS


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

def evaluate_auc(model, X_val, y_val):
    """
    ROC-AUC on the validation set. This is the fixed competition metric.
    Higher is better (1.0 = perfect, 0.5 = random chance).
    model must implement predict_proba(X) -> array of shape (N, 2).
    """
    proba = model.predict_proba(X_val)[:, 1]
    return roc_auc_score(y_val, proba)


# ---------------------------------------------------------------------------
# Submission helper (imported by train.py)
# ---------------------------------------------------------------------------

def make_submission(model, X_test, test_ids, path="submission.csv"):
    """Write submission.csv with binary Churn predictions (0/1)."""
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    pd.DataFrame({ID_COL: test_ids, TARGET_COL: preds}).to_csv(path, index=False)
    print(f"Submission saved to {path} ({len(test_ids):,} rows)")


# ---------------------------------------------------------------------------
# Main — sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Train CSV : {TRAIN_CSV}")
    print(f"Test CSV  : {TEST_CSV}")
    print()
    print("Loading data...")
    X_train, y_train, X_val, y_val, X_test, test_ids, feature_names = load_data()
    print(f"X_train   : {X_train.shape}  |  churn rate: {y_train.mean():.3f}")
    print(f"X_val     : {X_val.shape}  |  churn rate: {y_val.mean():.3f}")
    print(f"X_test    : {X_test.shape}")
    print(f"Features  : {feature_names}")
    print()
    print("Data looks good. Ready to train.")
