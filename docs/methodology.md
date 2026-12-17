# Methodology

## Dataset and target

The default source is the UCI Default of Credit Card Clients dataset (ID 350). The target, `default.payment.next.month`, indicates the observed next-month payment-default outcome.

## Data checks

Credence reports row and column counts, missing cells, duplicate rows, target availability, and target missingness. These are diagnostic checks; the MVP does not silently repair or delete records.

## Portfolio metrics

The observed default rate is the mean of the binary target among labelled rows. Segment comparisons are descriptive and do not establish causation.

## SQL layer

DuckDB runs a fixed aggregate query over the in-memory DataFrame. The MVP does not execute SQL generated from natural-language user input.

## Predictive model

The MVP compares Logistic Regression and Random Forest using a stratified 80/20 train/test split and a fixed random seed. Preprocessing is fitted inside a scikit-learn Pipeline to reduce leakage. The ID field is excluded. Reported metrics include accuracy, precision, recall, F1 and ROC-AUC.

The model is an exploratory baseline. It is not calibrated or externally validated, and it is not assessed for fairness, legal compliance, or suitability for real credit decisions.

## AI analyst

Gemini receives the user's question and a compact aggregate summary. It does not receive row-level customer records. The prompt instructs the model not to invent facts, infer causality, or make lending decisions. LLM output must still be checked by an analyst.
