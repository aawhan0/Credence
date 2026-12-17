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

The MVP compares Logistic Regression and Random Forest using a stratified 80/20 train/test split. The 80% training partition is split again into a fit partition and a validation partition; the validation partition selects an operating probability threshold by maximum F1 across thresholds from 0.20 to 0.80. The pipeline is then refitted on the complete 80% training partition, and the untouched 20% test partition is used once for final evaluation at that selected threshold. Preprocessing is fitted inside a scikit-learn Pipeline to reduce leakage. The ID field is excluded. Demographic codes (`SEX`, `EDUCATION`, `MARRIAGE`) and repayment-status codes (`PAY_0`, `PAY_2`–`PAY_6`) are treated as categorical features rather than continuous measurements. Reported test metrics include accuracy, precision, recall, F1, balanced accuracy, specificity, ROC-AUC and PR-AUC (average precision). Majority-class baseline accuracy is displayed for context.

The model is an exploratory baseline. Top model signals are shown using Random Forest feature importance or absolute Logistic Regression coefficients. These are model-specific associations, not causal explanations. The source includes demographic fields, and no fairness assessment has been performed. The model is not calibrated or externally validated, and it is not assessed for legal compliance or suitability for real credit decisions.

## AI analyst

Gemini receives the user's question and an allowlisted aggregate context (portfolio counts, rates, source name, and column names). The wrapper discards arbitrary extra keys, including row-level records, before constructing the API request. Core behavior rules are sent separately through the SDK's system-instruction configuration; the analyst question is explicitly treated as untrusted input. Empty questions and questions over 2,000 characters are rejected locally. These safeguards reduce accidental disclosure and prompt-injection risk but do not guarantee model correctness. LLM output must still be checked by an analyst.
