"""
Create a Kaggle submission for IEEE-CIS Fraud Detection.
Retrains LightGBM on ALL labelled training data, predicts the test set
and writes submission.csv (TransactionID, isFraud probability).

Run train_lgbm.py first (it saves models/lgbm.joblib).
Run: python make_submission.py
"""
import gc

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

# Number of trees found by early stopping in train_lgbm.py, plus 10%
# because the final model sees about 25% more data.
BEST_ITER = joblib.load("models/lgbm.joblib").best_iteration_
N_TREES = int(BEST_ITER * 1.1)
print("Training with", N_TREES, "trees")


def shrink(df):
    for c in df.select_dtypes("float64"):
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes("int64"):
        df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def load(path):
    chunks = [shrink(ch) for ch in pd.read_csv(path, chunksize=100_000)]
    return pd.concat(chunks, ignore_index=True)


# 1. Load and join train
train = load("data/raw/train_transaction.csv")
ident = load("data/raw/train_identity.csv")
train = train.merge(ident, on="TransactionID", how="left")
del ident
gc.collect()

# 2. Load and join test (test identity columns use "-" instead of "_")
test = load("data/raw/test_transaction.csv")
ident = load("data/raw/test_identity.csv")
ident.columns = [c.replace("-", "_") for c in ident.columns]
test = test.merge(ident, on="TransactionID", how="left")
del ident
gc.collect()

# 3. Prepare features: same columns, same order in train and test
y = train.pop("isFraud")
ids = test["TransactionID"].copy()
train = train.drop(columns=["TransactionID", "TransactionDT"])
test = test.drop(columns=["TransactionID", "TransactionDT"])[train.columns]

# 4. Text columns -> category, using the SAME categories in train and test
for c in train.columns:
    if not pd.api.types.is_numeric_dtype(train[c]):
        cats = sorted(set(train[c].dropna().unique()) | set(test[c].dropna().unique()), key=str)
        dtype = pd.CategoricalDtype(cats)
        train[c] = train[c].astype(dtype)
        test[c] = test[c].astype(dtype)
gc.collect()

# 5. Train on all labelled data (same settings as train_lgbm.py)
model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=N_TREES,
    learning_rate=0.05,
    num_leaves=64,
    colsample_bytree=0.5,
    subsample=0.8,
    subsample_freq=1,
    min_child_samples=50,
    random_state=42,
    verbose=-1,
)
model.fit(train, y)
joblib.dump(model, "models/lgbm_full.joblib")

# 6. Predict in chunks to save memory
preds = np.concatenate([
    model.predict_proba(test.iloc[i:i + 100_000])[:, 1]
    for i in range(0, len(test), 100_000)
])

# 7. Build the file in the exact order of sample_submission.csv
sub = pd.DataFrame({"TransactionID": ids.values, "isFraud": preds})
sample = pd.read_csv("data/raw/sample_submission.csv")
assert len(sub) == len(sample), "Row count differs from sample_submission"
assert set(sub["TransactionID"]) == set(sample["TransactionID"]), "IDs differ"
sub = sample[["TransactionID"]].merge(sub, on="TransactionID", how="left")
sub.to_csv("submission.csv", index=False)
print("Saved submission.csv with", len(sub), "rows")
print(sub["isFraud"].describe())