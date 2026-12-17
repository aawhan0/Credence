# Methodology

## Dataset and target

The default source is the UCI Default of Credit Card Clients dataset (ID 350). The target, `default.payment.next.month`, indicates the observed next-month payment-default outcome.

## Data checks

Credence reports row and column counts, missing cells, duplicate rows, target availability, target missingness, and non-binary or otherwise invalid target labels. Invalid and missing labels are excluded from portfolio-rate calculations and model training. Source rows are not silently repaired or deleted.

The column profile shows data types, non-null counts, missing counts, and distinct-value counts. Numeric histograms and pairwise Pearson correlations are limited to numeric measurements; coded categories such as `SEX`, `EDUCATION`, `MARRIAGE`, and repayment-status fields are excluded rather than treated as continuous values. The binary target may be included in the correlation matrix for exploratory comparison. Correlations are descriptive, not causal.

## Portfolio metrics

The observed default rate is the mean of the binary target among labelled rows. Segment comparisons are descriptive and do not establish causation.

## SQL layer

DuckDB runs a fixed aggregate query over the in-memory DataFrame. The MVP does not execute SQL generated from natural-language user input.

## Predictive model

The MVP compares Logistic Regression and Random Forest using a stratified 80/20 train/test split and a fixed random seed. Preprocessing is fitted inside a scikit-learn Pipeline to reduce leakage. The ID field is excluded. Demographic codes (`SEX`, `EDUCATION`, `MARRIAGE`) and repayment-status codes (`PAY_0`, `PAY_2`–`PAY_6`) are treated as categorical features rather than continuous measurements. Reported metrics include accuracy, precision, recall, F1 and ROC-AUC.

The model is an exploratory baseline. Top model signals are shown using Random Forest feature importance or absolute Logistic Regression coefficients. These are model-specific associations, not causal explanations. The source includes demographic fields, and no fairness assessment has been performed. The model is not calibrated or externally validated, and it is not assessed for legal compliance or suitability for real credit decisions.

## AI analyst

Gemini receives the user's question and a compact aggregate summary. It does not receive row-level customer records. The prompt instructs the model not to invent facts, infer causality, or make lending decisions. LLM output must still be checked by an analyst.
