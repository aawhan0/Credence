from __future__ import annotations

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


def train_model(frame: pd.DataFrame, model_name: str = "Logistic Regression") -> dict:
    data = frame.dropna(subset=[TARGET]).copy()
    y = pd.to_numeric(data[TARGET], errors="coerce")
    valid = y.notna()
    data, y = data.loc[valid], y.loc[valid].astype(int)
    X = data.drop(columns=[TARGET], errors="ignore")
    X = X.drop(columns=["ID", "id"], errors="ignore")
    # These UCI fields are category codes, not continuous measurements.
    for column in ["SEX", "EDUCATION", "MARRIAGE"]:
        if column in X.columns:
            X[column] = X[column].astype("string")

    if y.nunique() != 2:
        raise ValueError("Target must contain exactly two classes (0 and 1).")
    if len(X) < 50:
        raise ValueError("At least 50 labelled rows are required for a useful split.")

    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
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
        "Precision": float(precision_score(y_test, pred, zero_division=0)),
        "Recall": float(recall_score(y_test, pred, zero_division=0)),
        "F1": float(f1_score(y_test, pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, probabilities)),
    }
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, pred),
        "report": classification_report(y_test, pred, zero_division=0, output_dict=True),
        "test_size": int(len(y_test)),
        "model_name": model_name,
    }
