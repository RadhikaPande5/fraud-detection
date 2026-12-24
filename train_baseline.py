"""
Baseline fraud model for the IEEE-CIS dataset. (Logistic Regression)
Run:    python train_baseline.py
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import os
os.makedirs("models", exist_ok=True)


# 1. Load and join the two tables (identity info exists only for some transactions)
trans = pd.read_csv("data/raw/train_transaction.csv")
ident = pd.read_csv("data/raw/train_identity.csv")
df = trans.merge(ident, on="TransactionID", how="left")

# 2. Time-based split: train on the past, test on the future (like real life).
#    A random split would leak future patterns into training.
df = df.sort_values("TransactionDT").reset_index(drop=True)
y = df["isFraud"]
X = df.drop(columns=["isFraud", "TransactionID", "TransactionDT"])
X = X.astype({c: "float32" for c in X.select_dtypes("number").columns})
cut = int(len(df) * 0.8)
X_train, X_test = X.iloc[:cut], X.iloc[cut:]
y_train, y_test = y.iloc[:cut], y.iloc[cut:]

# 3. Split columns by type
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
num_cols = X.select_dtypes(include="number").columns.tolist()

# 4. Preprocessing: each column type gets its own steps
numeric = Pipeline([
    ("impute",SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
])
preprocess = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols),
])

# 5. Full pipeline = preprocessing + model.
#    class_weight="balanced" handles the imbalance without SMOTE (try SMOTE later).
model = Pipeline([
    ("prep", preprocess),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=500)),
])
model.fit(X_train, y_train)

# 6. Evaluate. PR-AUC matters most for imbalanced data.
proba = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
print("PR-AUC :", round(average_precision_score(y_test, proba), 4))
print(classification_report(y_test, proba > 0.5, digits=3))

# 7. Save the whole pipeline (preprocessing + model together)
joblib.dump(model, "models/baseline.joblib")
