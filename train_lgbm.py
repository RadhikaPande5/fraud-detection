"""
LightGBM model for IEEE-CIS fraud detection (memory-friendly for 8 GB RAM).
Setup:  pip install lightgbm pyarrow
Run:    python train_lgbm.py
"""
import gc
import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

NROWS = None  # set to 200000 for a quick test run, None for the full data
os.makedirs("models", exist_ok=True)


def shrink(df):
    """float64 -> float32 and int64 -> smallest int: halves numeric memory."""
    for c in df.select_dtypes("float64"):
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes("int64"):
        df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def load(path, nrows=None):
    chunks = [shrink(ch) for ch in pd.read_csv(path, nrows=nrows, chunksize=100_000)]
    df = pd.concat(chunks, ignore_index=True)
    # text columns -> category (LightGBM handles these natively, no encoding needed)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("category")
    return df


# 1. Load and join
trans = load("data/raw/train_transaction.csv", NROWS)
ident = load("data/raw/train_identity.csv")
df = trans.merge(ident, on="TransactionID", how="left")
del trans, ident
gc.collect()

# 2. Time-based split: train on the past, validate on the future
df = df.sort_values("TransactionDT").reset_index(drop=True)
y = df.pop("isFraud")
# TransactionID is just a label; TransactionDT is dropped because the model
# cannot extrapolate to future time values
X = df.drop(columns=["TransactionID", "TransactionDT"])
del df
gc.collect()

cut = int(len(X) * 0.8)
X_train, X_val = X.iloc[:cut], X.iloc[cut:]
y_train, y_val = y.iloc[:cut], y.iloc[cut:]
print("Train:", X_train.shape, "| Val:", X_val.shape)
print("Fraud rate  train: %.4f  val: %.4f" % (y_train.mean(), y_val.mean()))

# 3. Train. No scaling or imputing needed: LightGBM handles missing values itself.
model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=64,
    colsample_bytree=0.5,   # use half the columns per tree: faster, less memory
    subsample=0.8,
    subsample_freq=1,
    min_child_samples=50,
    random_state=42,
    verbose=-1,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric=["average_precision", "auc"],
    callbacks=[
        lgb.early_stopping(100, first_metric_only=True),  # stops when PR-AUC stops improving
        lgb.log_evaluation(100),
    ],
)

# 4. Evaluate
proba = model.predict_proba(X_val)[:, 1]
print("\nBest iteration:", model.best_iteration_)
print("ROC-AUC:", round(roc_auc_score(y_val, proba), 4))
print("PR-AUC :", round(average_precision_score(y_val, proba), 4))

# 5. Precision/recall at different thresholds (this is how you pick a threshold)
print("\nthreshold  precision  recall  flagged")
for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]:
    flagged = proba >= t
    tp = (flagged & (y_val == 1)).sum()
    prec = tp / max(flagged.sum(), 1)
    rec = tp / (y_val == 1).sum()
    print(f"{t:>8}  {prec:>9.3f}  {rec:>6.3f}  {flagged.sum():>7}")

# 6. Top features
imp = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
print("\nTop 15 features (by gain):")
print(imp.sort_values(ascending=False).head(15).round(0))

# 7. Save
joblib.dump(model, "models/lgbm.joblib")
print("\nSaved models/lgbm.joblib")
