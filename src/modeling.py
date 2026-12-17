from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TARGET


SUPPORTED_MODELS = {"Logistic Regression", "Random Forest"}
UCI_CATEGORICAL_COLUMNS = [
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
]


def train_model(frame: pd.DataFrame, model_name: str = "Logistic Regression") -> dict:
    """Train a baseline classifier and evaluate it on a stratified holdout set."""
    if TARGET not in frame.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    if model_name not in SUPPORTED_MODELS:
        choices = ", ".join(sorted(SUPPORTED_MODELS))
        raise ValueError(f"Unsupported model '{model_name}'. Choose one of: {choices}.")

    y_all = pd.to_numeric(frame[TARGET], errors="coerce")
    labelled = y_all.notna()
    data = frame.loc[labelled].copy()
    y_numeric = y_all.loc[labelled]

    if not y_numeric.isin([0, 1]).all():
        invalid = sorted(y_numeric.loc[~y_numeric.isin([0, 1])].unique().tolist())
        raise ValueError(f"Target must contain only 0 and 1; found: {invalid}.")
    y = y_numeric.astype(int)
    if y.nunique() != 2:
        raise ValueError("Target must contain both classes (0 and 1).")
    if len(data) < 50:
        raise ValueError("At least 50 labelled rows are required for a useful split.")
    if int(y.value_counts().min()) < 2:
        raise ValueError("At least two labelled examples from each target class are required.")

    X = data.drop(columns=[TARGET, "ID", "id"], errors="ignore")
    if X.empty:
        raise ValueError("No usable feature columns remain after excluding the target and ID.")

    # UCI demographic and repayment-status codes are categories, not measurements.
    for column in UCI_CATEGORICAL_COLUMNS:
        if column in X.columns:
            X[column] = X[column].astype("string")

    # Include pandas StringDtype explicitly. The UCI category fields above use it.
    categorical = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    unsupported = [c for c in X.columns if c not in categorical and c not in numeric]
    if unsupported:
        raise ValueError(
            "Unsupported feature column types: "
            + ", ".join(map(str, unsupported))
            + ". Convert these columns to numeric or string values before training."
        )

    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))

    prep = ColumnTransformer(transformers)
    if model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=180, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )
    else:
        estimator = LogisticRegression(
            max_iter=1200, class_weight="balanced", random_state=42
        )

    pipeline = Pipeline([("preprocess", prep), ("model", estimator)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, pred)),
        "Precision": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, probabilities)),
    }
    fitted_model = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if hasattr(fitted_model, "feature_importances_"):
        signal_strength = fitted_model.feature_importances_
    else:
        signal_strength = np.abs(fitted_model.coef_).ravel()
    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": signal_strength,
    }).sort_values("importance", ascending=False).head(20).reset_index(drop=True)

    return {
        "pipeline": pipeline,
        "feature_importance": feature_importance,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
        "report": classification_report(
            y_test, pred, labels=[0, 1], output_dict=True, zero_division=0
        ),
        "test_size": int(len(y_test)),
        "model_name": model_name,
    }
