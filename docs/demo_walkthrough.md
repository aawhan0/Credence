# Credence — demo walkthrough

Use this as a 3–5 minute project walkthrough. Do not present model metrics until you have run the application and generated them from the selected dataset.

## 1. Problem and objective

"Credence is a local-first credit portfolio analytics MVP. It brings together dataset ingestion, data-quality checks, portfolio-level analysis, a baseline classification workflow, and an optional AI analyst for explaining aggregate findings."

The project uses the public UCI Default of Credit Card Clients dataset. Its target is the observed next-month payment-default outcome. The app is an analytics demonstration, not a credit approval or rejection system.

## 2. Data ingestion and quality

Show the UCI dataset loader or the CSV upload path. Explain that the app checks missing cells, duplicate rows, missing target labels, and invalid target values. Rows with missing or invalid target labels remain visible in the workspace but are excluded from default-rate calculations and model training.

Open the column profile to show data types, non-null counts, missing counts, and distinct counts. Use a numeric histogram and correlation matrix to demonstrate exploratory analysis. Explain that correlations are descriptive and do not establish causation.

## 3. Portfolio analytics and SQL

Show record count, observed default count, default rate, and non-default count. Point out that the default rate is calculated only on valid labelled records.

Show the segment comparison and the DuckDB aggregate. Explain that the app executes a fixed aggregate query over an in-memory DataFrame; it does not execute SQL generated from natural-language input.

## 4. Predictive baseline

Train Logistic Regression, then optionally compare with Random Forest. Walk through the untouched test metrics: accuracy, precision, recall, F1, balanced accuracy, specificity, ROC-AUC, and PR-AUC (average precision). Explain why accuracy alone can be misleading when target classes are imbalanced. Show the majority-class baseline for context. The operating threshold is selected on a validation partition by maximum F1; the final 20% test partition is not used for threshold selection.

Show the validation threshold table and chart, the final test confusion matrix, and top model signals. Be explicit that signal strength is model-specific, is not a causal explanation, and must not be converted into a lending rule. The pipeline uses a stratified 80/20 split and fits preprocessing within the training pipeline.

## 5. AI analyst

Once a Gemini API key has been configured locally, ask a question about the aggregate portfolio results. Explain that the integration sends the question and aggregate context—not individual customer rows. The prompt constrains the model to the supplied facts and asks it not to invent figures, infer causation, or make lending decisions.

Do not claim that generated text is guaranteed correct. Treat it as a first-draft explanation that an analyst must verify.

## 6. Limitations and next steps

Be transparent about what the MVP does not do:

- It is not production credit-risk software and is not suitable for real lending decisions.
- The models have not been calibrated, externally validated, or audited for fairness.
- The project does not yet include time-series forecasting, hyperparameter optimization, or Power BI integration.
- Uploaded data remains in the local app session, but users should still avoid uploading confidential customer information into an unreviewed development environment.
- Gemini is optional; the analytics and modeling tabs do not require an API key.

A sensible next step is to add a reproducible evaluation report and domain-specific validation rules once the initial app has been tested end to end.
