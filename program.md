# autoresearch — Customer Churn (Kaggle Playground S6E3)

Binary classification: predict whether a telecom customer will churn.
Competition: https://www.kaggle.com/competitions/playground-series-s6e3/overview
Metric: **val_auc** (ROC-AUC on the validation set) — **higher is better**.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar25`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data loading, preprocessing, evaluation. Do not modify.
   - `train.py` — the file you modify. Model, hyperparameters, feature engineering.
4. **Verify data exists**: Check that `train.csv`, `test.csv`, and `sample_submission.csv` are present in the repo directory. If not, tell the human to download them from Kaggle.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Run experiments as: `uv run train.py > run.log 2>&1`

**What you CAN do:**
- Modify `train.py` — this is the only file you edit.
  - Change the model (LightGBM, XGBoost, sklearn ensembles, PyTorch neural nets, etc.)
  - Change hyperparameters (learning rate, depth, regularization, etc.)
  - Add feature engineering (interactions, ratios, target encoding, etc.)
  - Change the train/val strategy (e.g. cross-validation, different splits)
  - Ensemble multiple models

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. The `evaluate_auc` function is the fixed ground-truth metric.
- Download external data or use data outside `train.csv` / `test.csv`.
- Install new packages unless they are already in `pyproject.toml`.

**The goal: maximize val_auc.** The metric is ROC-AUC on a fixed 20% stratified validation split (defined in `prepare.py`). Higher is better. The competition baseline for this dataset is around 0.85–0.88.

**Feature reference** (19 features total from `prepare.py`):

| Feature          | Type        | Notes                                   |
|------------------|-------------|-----------------------------------------|
| gender           | categorical | Male / Female                           |
| SeniorCitizen    | numeric     | 0 or 1                                  |
| Partner          | categorical | Yes / No                                |
| Dependents       | categorical | Yes / No                                |
| tenure           | numeric     | months as customer                      |
| PhoneService     | categorical | Yes / No                                |
| MultipleLines    | categorical | Yes / No / No phone service             |
| InternetService  | categorical | DSL / Fiber optic / No                  |
| OnlineSecurity   | categorical | Yes / No / No internet service          |
| OnlineBackup     | categorical | Yes / No / No internet service          |
| DeviceProtection | categorical | Yes / No / No internet service          |
| TechSupport      | categorical | Yes / No / No internet service          |
| StreamingTV      | categorical | Yes / No / No internet service          |
| StreamingMovies  | categorical | Yes / No / No internet service          |
| Contract         | categorical | Month-to-month / One year / Two year    |
| PaperlessBilling | categorical | Yes / No                                |
| PaymentMethod    | categorical | 4 payment types                         |
| MonthlyCharges   | numeric     | dollars per month                       |
| TotalCharges     | numeric     | total billed (NaN→0 in preprocessing)   |

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds a lot of complexity isn't worth it. Removing a component and getting equal or better results is a win.

## Output format

The script prints a summary like this:

```
---
val_auc:          0.876543
best_iteration:   412
training_seconds: 18.3
total_seconds:    21.7
num_features:     19
```

Extract the key metric from the log:

```
grep "^val_auc:" run.log
```

If `val_auc:` is absent, the run crashed. Check:

```
tail -n 50 run.log
```

A `submission.csv` is also written each run — contains the test predictions.

## Logging results

Log to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions). Do NOT commit this file.

```
commit	val_auc	status	description
```

1. git commit hash (short, 7 chars)
2. val_auc achieved (e.g. 0.876543) — use 0.000000 for crashes
3. status: `keep`, `discard`, or `crash`
4. short description of what this experiment tried

Example:

```
commit	val_auc	status	description
a1b2c3d	0.865200	keep	baseline LightGBM
b2c3d4e	0.871400	keep	increase num_leaves to 127
c3d4e5f	0.863000	discard	switch to LogisticRegression
d4e5f6g	0.000000	crash	OOM on RandomForest with 1000 trees
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar25`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on.
2. Tune `train.py` with an experimental idea by directly editing the code.
3. `git commit`
4. Run: `uv run train.py > run.log 2>&1`
5. Extract results: `grep "^val_auc:" run.log`
6. If empty, the run crashed. Read `tail -n 50 run.log` and attempt a fix. Give up after a few failed attempts.
7. Record in `results.tsv`.
8. If val_auc **improved** (higher), "advance" — keep the commit.
9. If val_auc is equal or worse, `git reset --hard HEAD~1` to discard.

**Timeout**: If a run exceeds 15 minutes, kill it and treat as a crash.

**Crashes**: Fix dumb mistakes (typos, missing imports) and re-run. If the idea is fundamentally broken, log it as crash and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. You are autonomous. If you run out of ideas, try: feature engineering (interactions, polynomial features, ratios like TotalCharges/tenure), different model families (XGBoost, CatBoost, sklearn GBM), model stacking, different validation strategies, or hyperparameter search.

**Ideas to try** (ordered roughly by expected impact):
- Feature engineering: `TotalCharges / (tenure + 1)`, binary flags for no-internet/no-phone service, `tenure` buckets
- LightGBM tuning: `num_leaves`, `min_child_samples`, `learning_rate`, `colsample_bytree`
- XGBoost or CatBoost as alternatives (both available via pip if not installed — check pyproject.toml first)
- Stacking: train multiple models and blend their probabilities
- Target encoding for high-cardinality categoricals
- Cross-validation instead of a single val split (more stable AUC estimate)
