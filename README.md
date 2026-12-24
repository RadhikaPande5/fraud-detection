# Fraud Detection on the IEEE-CIS Dataset

An end-to-end machine learning project that predicts whether an online transaction is fraudulent, built on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) data from Vesta Corporation.

A LightGBM model reaches **PR-AUC 0.604** and **ROC-AUC 0.917** on a time-based hold-out set, compared with PR-AUC 0.201 for a Logistic Regression baseline.

## Problem

Given a transaction (amount, card, address, email domain, device and other attributes), predict the probability that it is fraud. This is binary classification on heavily imbalanced data: only about 3.5% of the 590,540 training transactions are fraud.

Because of the imbalance, accuracy is misleading (predicting "never fraud" is already 96.5% accurate). I use **PR-AUC** as the main metric, and report ROC-AUC (the Kaggle competition metric) alongside it.

## Results

Evaluated on the most recent 20% of training transactions (118,108 rows, 4,064 frauds).

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.833 | 0.200 |
| LightGBM | **0.917** | **0.604** |

A random classifier would score a PR-AUC of about 0.034 (the fraud rate).

**Kaggle late submission:** ROC-AUC = 0.926 (public) / 0.898 (private)

### Choosing a decision threshold

The model outputs a fraud probability. The threshold decides which transactions get flagged, and it is a business decision:

| Threshold | Precision | Recall | Transactions flagged |
|---|---|---|---|
| 0.05 | 0.418 | 0.652 | 6,335 |
| 0.10 | 0.565 | 0.579 | 4,164 |
| 0.20 | 0.705 | 0.503 | 2,896 |
| 0.30 | 0.773 | 0.449 | 2,357 |
| 0.50 | 0.861 | 0.375 | 1,772 |
| 0.70 | 0.902 | 0.307 | 1,384 |

At the default 0.5 threshold the baseline flags about 5-6 false alarms per caught fraud, versus roughly 1 in LightGBM at a similar recall (threshold 0.05).

If a missed fraud costs much more than reviewing a false alarm, a low threshold (0.05 to 0.10) is preferable. If blocking genuine customers is costly, a higher one (0.3 to 0.5) is. 
I would deploy at a threshold of ~0.1: it catches 58% of fraud with 57% precision, a reasonable balance if a missed fraud costs more than a manual review.

## Approach

1. **Data:** joined `train_transaction.csv` and `train_identity.csv` on `TransactionID` (identity data exists for only some transactions). 431 features after dropping `TransactionID` and `TransactionDT`.
2. **Memory optimisation:** numeric columns downcast to `float32`/small ints, text columns stored as `category`, and files read in chunks, so the whole project runs on an 8 GB laptop.
3. **Time-based split:** transactions sorted by `TransactionDT`, first 80% for training and last 20% for validation. Kaggle's test set comes from a later period, so a random split would give over-optimistic scores.
4. **Baseline:** Logistic Regression in a scikit-learn `Pipeline` with median imputation, scaling, one-hot encoding and `class_weight="balanced"` (max 500 iterations; the solver does not fully converge, which is acceptable for a baseline).
5. **Main model:** LightGBM, which handles missing values and categorical columns natively. Early stopping on validation PR-AUC (best iteration: 1,760 trees).
6. **Submission:** retrained on all labelled data with the same settings and predicted the Kaggle test set.

## Findings from EDA

- **Heavy imbalance:** 3.5% of transactions are fraud.
- **Missing values carry signal.** Many columns are over 85% empty, but missingness is informative. For `D7`, the fraud rate is 14.9% when a value is present versus 2.7% when it is missing. For `dist2` it is 9.9% versus 3.1%. Mostly-empty columns were therefore kept rather than dropped.
- **V columns come in blocks** that are missing on exactly the same rows (for example `V138` to `V162` share the same missing rate).
- **Most important features (by gain):** `V258`, `C1`, `card1`, `card2`, `DeviceInfo`, `TransactionAmt`, `C14`, `addr1`, `C13`, `V294`.

## Limitations

- Most columns (`C`, `D`, `M`, `V`) are anonymised, so feature importance cannot be fully explained in business terms.
- Card and address features (`card1`, `card2`, `addr1`) probably work partly as identifiers of cards seen before in fraud. This helps on this dataset but may generalise poorly to new cards or a different time period.
- Early stopping used the same validation set as the reported scores, so those scores are slightly optimistic. The Kaggle score is the unbiased check.
- Results come from a single time-based split, not repeated cross-validation.
- The private score (0.898) is lower than both the public score (0.926) and my validation score (0.917). The test period is later than the training data, so fraud patterns drift; this is the main limitation of a model trained on a single historical window.

## Project structure

```
fraud-detection/
├── data/raw/               # Kaggle CSVs (not committed)
├── notebooks/01_eda.ipynb  # exploration
├── models/                 # saved models (not committed)
├── train_baseline.py       # Logistic Regression baseline
├── train_lgbm.py           # LightGBM training and evaluation
├── make_submission.py      # retrain on all data and write submission.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate            # Windows (source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
```

1. Download the data from the [competition page](https://www.kaggle.com/c/ieee-fraud-detection/data) (accept the rules first) and place the five CSV files in `data/raw/`.
2. `python train_baseline.py`
3. `python train_lgbm.py`
4. `python make_submission.py`, then upload `submission.csv` with "Late Submission" on the competition page.

## Next steps

- [ ] Hyperparameter tuning with Optuna, optimising PR-AUC
- [ ] Feature engineering (email-domain grouping, aggregations per card)
- [ ] SHAP plots to explain individual predictions
- [ ] Streamlit or FastAPI demo that returns a fraud probability for a transaction
- [ ] Compare against XGBoost and Random Forest on the same split

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, joblib

## License

MIT License. See [LICENSE](LICENSE) for details. The dataset is not included and remains subject to the Kaggle competition rules.