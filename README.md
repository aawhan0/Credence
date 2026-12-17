# Credence

**Private financial intelligence and credit-risk analytics MVP.**

Credence analyses the UCI Default of Credit Card Clients dataset. It combines data quality checks, portfolio analytics, DuckDB SQL, a baseline credit-default model, and an optional Gemini-powered business analyst.

> This is an educational analytics project using a public historical dataset. It is not a credit decisioning system and must not be used to approve or reject real applicants.

## MVP features

- Load the UCI dataset (30,000 records), normalize its `X1`–`X23` API fields to semantic names, or upload a CSV.
- Validate the target, missing values, invalid labels, and duplicate rows.
- Profile columns and explore numeric distributions, correlations, and default rates by segment, including latest repayment status (`PAY_0`).
- Run SQL aggregations with DuckDB.
- Train and evaluate Logistic Regression or Random Forest with validation-based threshold selection, balanced accuracy, specificity, ROC-AUC, PR-AUC, confusion matrices, and model-specific signal-strength summaries.
- Ask Gemini to explain aggregate results. The API is optional; the integration uses an allowlisted aggregate context and separate system instructions for safe, grounded responses.

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Run automated tests

Install the development dependencies and run the test suite:

```powershell
pip install -r requirements-dev.txt
pytest -q
```

The tests cover Streamlit startup, CSV and UCI loading, target-label validation, portfolio calculations, DuckDB aggregation, model preprocessing, and the AI key guard and aggregate-only Gemini prompt.

## Gemini setup (optional)

1. Create a free API key in [Google AI Studio](https://aistudio.google.com/).
2. Put it in `.env` as `GEMINI_API_KEY=...`.
3. Keep `.env` private. Never commit API keys or customer data.

Without a key, the rest of Credence works; the AI Analyst displays setup instructions.

## Dataset

Default dataset: [UCI Default of Credit Card Clients (ID 350)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). The app retrieves it using `ucimlrepo`. You can alternatively upload a CSV with the target column `default.payment.next.month`.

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
│   ├── architecture.md
│   ├── methodology.md
│   ├── data_dictionary.md
│   ├── demo_walkthrough.md
│   └── acceptance_checklist.md
├── tests/
├── .github/workflows/tests.yml
├── .env.example
├── .gitignore
├── requirements.txt
└── requirements-dev.txt
```

## Methodology and limitations

- The target is next-month payment default.
- `ID` is excluded from model features.
- The train/test split is stratified.
- Metrics include precision, recall, F1 and ROC-AUC; accuracy alone is not sufficient for an imbalanced target.
- The model is a demonstration baseline. It has not been calibrated, externally validated, or assessed for fairness or regulatory suitability.
- Dataset fields describe historical customers; associations are not causal explanations.
- Gemini receives only a compact aggregate summary and the user's question, not the row-level dataset.

## Status

The MVP implementation, documentation, automated tests, and GitHub Actions checks are in place. The application still needs a local end-to-end smoke test with the selected runtime and dataset source before it is presented as a verified running demo. The Gemini integration remains optional and requires a local API key.
