from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import TARGET, UCI_CATEGORICAL_COLUMNS


SUPPORTED_MODELS = {"Logistic Regression", "Random Forest"}
THRESHOLD_GRID = np.round(np.arange(0.20, 0.801, 0.05), 2)


def _build_pipeline(model_name: str, numeric: list[str], categorical: list[str]) -> Pipeline:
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

    preprocessor = ColumnTransformer(transformers)
    if model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    else:
        estimator = LogisticRegression(
            max_iter=1200,
            class_weight="balanced",
            random_state=42,
        )

    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def _metrics_at_threshold(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0

    return {
        "precision": float(precision_score(y_true, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "specificity": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
    }


def train_model(frame: pd.DataFrame, model_name: str = "Logistic Regression") -> dict:
    """Train, select a threshold on validation data, and evaluate once on a holdout test set."""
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
    if int(y.value_counts().min()) < 4:
        raise ValueError("At least four labelled examples from each target class are required.")

    X = data.drop(columns=[TARGET, "ID", "id"], errors="ignore")
    if X.empty:
        raise ValueError("No usable feature columns remain after excluding the target and ID.")

    # UCI demographic and repayment-status codes are categories, not measurements.
    for column in UCI_CATEGORICAL_COLUMNS:
        if column in X.columns:
            X[column] = X[column].astype("string")

    categorical = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    unsupported = [column for column in X.columns if column not in categorical and column not in numeric]
    if unsupported:
        raise ValueError(
            "Unsupported feature column types: "
            + ", ".join(map(str, unsupported))
            + ". Convert these columns to numeric or string values before training."
        )

    # Outer split: the test partition is not used for threshold selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Inner split: select the operating threshold using training-only validation data.
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train, y_train, test_size=0.25, random_state=43, stratify=y_train
    )

    selection_pipeline = _build_pipeline(model_name, numeric, categorical)
    selection_pipeline.fit(X_fit, y_fit)
    validation_probabilities = selection_pipeline.predict_proba(X_validation)[:, 1]

    threshold_rows = []
    for threshold in THRESHOLD_GRID:
        row = {"threshold": float(threshold)}
        row.update(_metrics_at_threshold(y_validation, validation_probabilities, float(threshold)))
        threshold_rows.append(row)

    threshold_analysis = pd.DataFrame(threshold_rows)
    # F1 is the stated operating-point objective. Ties prefer precision, then the higher threshold.
    selected_row = threshold_analysis.sort_values(
        ["f1", "precision", "threshold"],
        ascending=[False, False, False],
        kind="stable",
    ).iloc[0]
    selected_threshold = float(selected_row["threshold"])
    threshold_analysis["selected"] = np.isclose(
        threshold_analysis["threshold"], selected_threshold
    )

    # Refit on the complete 80% training partition after threshold selection.
    # The 20% test partition remains untouched until the final evaluation.
    pipeline = _build_pipeline(model_name, numeric, categorical)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    pred = (probabilities >= selected_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    metrics = {
        "Accuracy": float(accuracy_score(y_test, pred)),
        "Precision": float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_test, pred)),
        "Specificity": specificity,
        "ROC-AUC": float(roc_auc_score(y_test, probabilities)),
        "PR-AUC (Average Precision)": float(average_precision_score(y_test, probabilities)),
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
        "validation_size": int(len(y_validation)),
        "selected_threshold": selected_threshold,
        "threshold_objective": "F1",
        "threshold_analysis": threshold_analysis,
        "majority_baseline_accuracy": float(y_test.value_counts(normalize=True).max()),
        "model_name": model_name,
    }
