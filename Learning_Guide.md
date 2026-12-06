# Customer Churn Project Walkthrough

This demo uses synthetic customer records. Run the steps in the README before tracing a prediction.

## Data and preprocessing

- `scripts/generate_data.py` creates a demographics CSV and a SQLite service table.
- `src/data_ingestion.py` joins them by customer ID.
- `src/preprocessing.py` cleans missing charges, scales numeric values, and encodes categories.

## Training and evaluation

- `src/train.py` compares Logistic Regression, Random Forest, and XGBoost using ROC-AUC.
- `src/evaluate.py` creates ROC curves, a confusion matrix, and a feature importance chart.
- For a stricter evaluation, split data before fitting preprocessing, choose a model on validation data, and score it on a separate test set.

## Prediction

- `src/api.py` loads the saved model and exposes health and batch prediction endpoints.
- `src/dashboard.py` shows churn rates, model diagnostics, and an individual prediction form.
- `tests/test_api.py` checks endpoint responses and the prediction shape when a model is loaded.
