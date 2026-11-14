# CreditCard Fraud Detection

Our project compares machine learning methods for detecting credit card fraud using the IEEE-CIS dataset.

## Files

- `notebooks/` — our Jupyter notebooks for exploring the data and building models.
- `data/` — put the downloaded dataset here. This folder's data files stay on your computer.
- `requirements.txt` — Python libraries we need.

## Getting started

1. Clone this repository using GitHub Desktop. The exploration and preparation work is currently on the `data/explore-and-prepare` branch; select that branch until it is merged into `main`.
2. Download `train_transaction.csv` from [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) and put it in `data/`. Each teammate downloads their own copy and follows Kaggle's competition rules.
3. Open a terminal in the project folder and run:

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

On Mac, use `python3` if `python` does not work.

Run these notebooks from top to bottom:

1. `notebooks/01_explore_data.ipynb` — training-data charts, missing values, and class balance.
2. `notebooks/02_prepare_data.ipynb` — time split, missing values, scaling, and category encoding.

The preparation notebook can also run on its own. It saves `prepared_data.npz`, `preprocessor.joblib`, and `preparation_summary.json` inside `data/`. These files stay local. The baseline uses 30 selected features; we can compare additional features later.

To load the prepared arrays in a new modeling notebook:

```python
import numpy as np
arrays = np.load("../data/prepared_data.npz")
X_train, y_train = arrays["X_train"], arrays["y_train"]
X_validation, y_validation = arrays["X_validation"], arrays["y_validation"]
# Save X_test / y_test for the final evaluation.
```

## Project goal

Compare Logistic Regression, Random Forest, and Isolation Forest to see how well they detect fraudulent transactions. We want to catch fraud while keeping false alarms manageable. Accuracy alone is not enough because most transactions are not fraud.

## Project plan and progress

### 1. Understand the data — completed

- Use the IEEE-CIS `train_transaction.csv` file: 590,540 transactions and 394 columns.
- Check duplicate transaction IDs, missing values, transaction amounts, and class balance.
- Explore feature relationships using training data only.
- Notebook: `notebooks/01_explore_data.ipynb`.

There were no duplicate transaction IDs. About 3.4% of training transactions are fraud, and many columns have missing values. Some fields are anonymized, so we should not guess their meanings.

### 2. Prepare the data — completed for our first version

- Start with 30 selected input features to keep the project manageable.
- Split by transaction time: 354,324 training rows (60%), 118,108 validation rows (20%), and 118,108 test rows (20%).
- Fill missing numeric values with training medians and add missing-value indicators.
- Scale numeric features and encode categories using training data only.
- Save the prepared arrays and fitted preprocessor locally in `data/`.
- Notebook: `notebooks/02_prepare_data.ipynb`.

Both notebooks have run successfully on the full transaction file. The prepared arrays have 106 columns after encoding and missing-value indicators. We are using the transaction file only for now; adding the identity file or more features can be a later experiment.

### 3. Build baseline models — next

- Add a simple baseline that predicts every transaction as non-fraud to show why accuracy can be misleading.
- Train Logistic Regression and Random Forest on the prepared training set. Try class weights to address the imbalance.
- Train Isolation Forest on non-fraud training rows as an anomaly-detection comparison.
- Use the same data split for every model. Do not use transaction IDs or fraud labels as input features.
- Suggested notebooks: `03_logistic_regression.ipynb`, `04_random_forest.ipynb`, and `05_isolation_forest.ipynb`.

### 4. Compare and improve models

- Use validation data to compare precision, recall, F1, PR-AUC, and false-positive counts.
- Show a confusion matrix for each model. For PR-AUC, use the same calculation for all models, such as average precision from prediction scores.
- Choose model settings and decision thresholds using validation data. Make sure higher scores mean more likely fraud, including for Isolation Forest.
- Explain the tradeoff: catching more fraud can also flag more legitimate transactions.
- If time allows, compare additional features or the identity table. Record what changed and whether validation results improved.
- Suggested notebook: `06_compare_models.ipynb`.

### 5. Final evaluation and presentation

- Freeze the chosen models, features, and thresholds before evaluating on the held-out test set.
- Report test metrics and confusion matrices without using those results to tune the models again.
- Summarize the dataset, preparation, model comparison, best approach, and limitations in the final report and slides.
- Discuss anonymized fields, class imbalance, changing fraud patterns, and the limits of our selected features.

The Kaggle test files do not include fraud labels, so our labeled test set comes from the latest 20% of `train_transaction.csv`. Keep its outcomes out of model selection. Never fit preprocessing on validation or test data, and never oversample before splitting.

## Suggested team tasks

Choose owners together; these are tasks to claim, not assigned roles:

- **Data review:** review notebooks 01 and 02, explain the charts, and help teammates reproduce the preparation.
- **Logistic Regression:** build notebook 03 and record validation results.
- **Random Forest:** build notebook 04 and record validation results.
- **Isolation Forest:** build notebook 05 and record validation results.
- **Comparison and presentation:** combine results in notebook 06 and prepare the report/slides with input from everyone.

One person can take more than one task depending on team size. For each model, record the settings, threshold, validation metrics, and a short explanation of the results. Keep the same prepared data so comparisons are fair.

## Working together

- Pull the latest changes before you start. Until the preparation branch is merged, create model branches from `data/explore-and-prepare` so they include the notebooks.
- Use a separate branch for your work, then open a pull request so a teammate can check it before merging.
- Give notebooks simple names, like `01_explore_data.ipynb` and `03_models.ipynb`.
- Avoid editing the same notebook at the same time.
- Clear notebook outputs before uploading. Do not upload the dataset or passwords.
