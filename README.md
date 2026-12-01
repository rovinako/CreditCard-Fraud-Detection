# CreditCard Fraud Detection

Our project compares machine learning methods for detecting credit card fraud using the IEEE-CIS dataset.

## Files

- `notebooks/` — our Jupyter notebooks for exploring the data and building models.
- `data/` — put the downloaded dataset here. This folder's data files stay on your computer.
- `requirements.txt` — Python libraries we need.

## Getting started

1. Clone this repository using GitHub Desktop. Select the `main` branch for the latest shared project work.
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
3. `notebooks/03_build_models.ipynb` — train the three models and compare validation results. Run notebook 02 first.
4. `notebooks/04_validate_models.ipynb` - small number of model or feature changes using validation data only. Freeze the final choices, then evaluate once on the test split.

The preparation notebook can also run on its own. It saves `prepared_data.npz`, `preprocessor.joblib`, and `preparation_summary.json` inside `data/`. These files stay local. The baseline uses 30 selected features; we can compare additional features later.

To load the prepared arrays in a new modeling notebook:

```python
import numpy as np
arrays = np.load("../data/prepared_data.npz")
X_train, y_train = arrays["X_train"], arrays["y_train"]
X_validation, y_validation = arrays["X_validation"], arrays["y_validation"]
# Save X_test / y_test for the final evaluation.
```

Model training saves fitted models, validation scores, thresholds, and charts in `data/models/`. These files stay local. The notebook compares default thresholds and thresholds chosen for validation F1; the test set stays untouched. Training may take several minutes.

## Project plan

- Explore the data and check for missing values. **Done**
- Prepare the data and split it into training, validation, and test sets. **Done**
- Train Logistic Regression, Random Forest, and Isolation Forest. **First models done**
- Compare how well the models catch fraud and how many false alarms they make. **Initial validation comparison done**
- Use validation data to improve the models, then check the final results on test data.
- Summarize our results in the final report and presentation.

## Working together

- Pull the latest changes from `main` before you start, then create a branch for your work.
- Use a separate branch for your work, then open a pull request so a teammate can check it before merging.
- Give notebooks simple names, like `01_explore_data.ipynb` and `03_models.ipynb`.
- Avoid editing the same notebook at the same time.
- Clear notebook outputs before uploading. Do not upload the dataset or passwords.
