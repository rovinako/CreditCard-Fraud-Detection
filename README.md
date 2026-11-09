# CreditCard Fraud Detection

Team project comparing supervised machine learning and anomaly detection for credit card transaction fraud, with an emphasis on catching fraud while limiting false alarms.

## Dataset

[IEEE-CIS Fraud Detection on Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data), provided by Vesta and IEEE-CIS.

Each teammate downloads the data through their own Kaggle account and follows the competition rules. Do not commit or redistribute the dataset here.

Start with `train_transaction.csv` in `data/raw/`. Optionally add `train_identity.csv`, joining by `TransactionID` with a left join so transactions without identity information are retained. The competition test files lack public fraud labels; create our own evaluation splits from the labeled training data.

## Setup

Use Python 3.11 or newer. Clone this repository with GitHub Desktop, then open a terminal in the repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

On Windows, create the environment with `py -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`.

## Project folders

- `data/raw/`: local Kaggle files (ignored by Git).
- `data/processed/`: local prepared data (ignored by Git).
- `notebooks/`: exploration and experiment notebooks.
- `src/`: reusable preprocessing, training, and evaluation code.
- `reports/`: non-sensitive charts and written results.

## Planned experiments

1. Inspect missing values, feature types, and fraud prevalence.
2. Split labeled transactions chronologically using `TransactionDT`, reserving validation and test periods.
3. Fit preprocessing only on training data. Keep `isFraud` out of predictors and `TransactionID` out of model inputs.
4. Compare Logistic Regression and Random Forest with Isolation Forest. Document whether anomaly training uses mixed or legitimate-only transactions.
5. Choose model settings and decision thresholds using validation data only.
6. Evaluate once on held-out test data: precision, recall, F1, average precision (PR summary), false-positive rate, and confusion matrix. Preserve the natural fraud prevalence in evaluation data.

If resampling is used, apply it only inside training splits. Record random seeds, split boundaries, package versions, and feature choices. No models have been trained yet.

## Team collaboration

Read [CONTRIBUTING.md](CONTRIBUTING.md). Work on separate branches, open pull requests, and ask a teammate to review before merging into `main`. Use GitHub Issues to assign tasks.
