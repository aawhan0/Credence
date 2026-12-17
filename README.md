# Credence

Credence is a local Streamlit app for exploratory credit-portfolio analysis using the UCI Default of Credit Card Clients dataset or a compatible CSV.

> **Scope:** This is an educational analytics project, not a production credit-scoring or lending system. It must not be used to approve or reject applicants.

## What it does

- Loads the UCI dataset (30,000 records) or a CSV containing the target column `default.payment.next.month`.
- Summarizes labelled records, defaults, non-defaults and the observed default rate.
- Checks missing values, duplicate rows and invalid target labels; profiles columns and plots numeric distributions and correlations.
- Compares default rates across available segments and runs a fixed aggregate query with DuckDB.
- Trains Logistic Regression or Random Forest classifiers and reports test metrics, a confusion matrix and model signals.
- Optionally sends aggregate portfolio facts and the analyst's question to Gemini for a written explanation. The app does not send customer rows to Gemini.

## Run locally (Windows PowerShell)

Use Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit. The UCI loader needs internet access.

## Use a CSV

Upload a CSV from the app sidebar. It must contain the binary target column:

```text
default.payment.next.month
```

Target values must be `0` (no observed default) or `1` (observed default). Other columns are used as candidate features; an `ID` column is excluded from model training.

A small synthetic CSV can be used to check the upload and app workflow. Results from synthetic data are only a functional test and should not be presented as evidence of model performance.

## Optional Gemini setup

1. Copy `.env.example` to `.env`.
2. Add your API key to `GEMINI_API_KEY`.
3. Keep `.env` local; do not commit API keys or confidential data.

The default model is `gemini-3.8-flash`; `GEMINI_MODEL` can override it. The AI analyst is optional. Without a working key or API connection, the portfolio, data-quality and model tabs remain available.

The Gemini wrapper allowlists aggregate fields, keeps its system instructions separate from the analyst's question, and treats that question as untrusted input. These are safeguards, not a guarantee that generated text is correct; review AI responses before using them.

## Run checks

```powershell
pip install -r requirements-dev.txt
python -m compileall -q app.py src tests
python -m pytest -q
```

GitHub Actions runs the syntax check and tests on pushes and pull requests to `main`.

## Model approach and limitations

- Uses a stratified 80/20 train/test split.
- Selects the classification threshold using F1 on a validation split taken from the training data.
- Reports accuracy, precision, recall, F1, balanced accuracy, specificity, ROC-AUC and PR-AUC (average precision).
- Treats UCI demographic and repayment-status codes as categorical features and excludes `ID`.
- Displays feature importance for Random Forest or absolute coefficients for Logistic Regression. These are model-specific signals, not causal explanations.

The model is an exploratory baseline. It has not been calibrated, externally validated or assessed for fairness, legal compliance or suitability for real credit decisions. The source data is historical, and descriptive relationships do not establish causation.

## Project structure

```text
credence/
├── app.py
├── src/
│   ├── data.py
│   ├── analytics.py
│   ├── modeling.py
│   └── ai.py
├── docs/
├── tests/
├── .github/workflows/tests.yml
├── .env.example
├── requirements.txt
└── requirements-dev.txt
```

## References

- [UCI Default of Credit Card Clients (dataset 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [Google AI Studio](https://aistudio.google.com/) (optional Gemini API key)
