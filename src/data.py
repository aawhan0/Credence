from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TARGET = "default.payment.next.month"

# UCI dataset 350 exposes the original variables as X1..X23 through its API.
# Normalize those API labels to their documented semantic names for the app.
UCI_CATEGORICAL_COLUMNS = (
    "SEX", "EDUCATION", "MARRIAGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
)

UCI_FEATURE_NAME_MAP = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
}


@dataclass
class DataBundle:
    frame: pd.DataFrame
    source: str


def _clean_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    if cleaned.columns.duplicated().any():
        duplicates = cleaned.columns[cleaned.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names after trimming whitespace: {duplicates}")
    return cleaned


def missing_value_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a Pandas-version-compatible missing-count table."""
    return (
        frame.isna()
        .sum()
        .rename_axis("column")
        .reset_index(name="missing")
    )


def load_uci_dataset() -> DataBundle:
    """Fetch UCI dataset 350 and normalize its API column labels."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=350)
    features = _clean_column_names(dataset.data.features)
    features = features.rename(
        columns={
            name: semantic_name
            for name, semantic_name in UCI_FEATURE_NAME_MAP.items()
            if name in features.columns
        }
    )
    features = _clean_column_names(features)

    targets = dataset.data.targets
    if targets is None or targets.empty:
        raise ValueError("The UCI dataset response did not include a target column.")

    target = targets.iloc[:, 0].rename(TARGET)
    frame = pd.concat([features, target], axis=1)
    frame = _clean_column_names(frame)
    return DataBundle(frame=frame, source="UCI Default of Credit Card Clients")


def load_uploaded_csv(uploaded_file) -> DataBundle:
    """Load a CSV and require Credence's canonical binary target column."""
    frame = _clean_column_names(pd.read_csv(uploaded_file))
    if frame.empty:
        raise ValueError("The uploaded CSV has no data rows.")
    if TARGET not in frame.columns:
        raise ValueError(f"CSV must contain target column: {TARGET}")
    return DataBundle(frame=frame, source=getattr(uploaded_file, "name", "Uploaded CSV"))


def numeric_measurement_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric measurement fields, excluding IDs, targets, and coded categories."""
    excluded = set(UCI_CATEGORICAL_COLUMNS) | {"ID", "id", TARGET}
    return [
        str(column)
        for column in frame.select_dtypes(include="number").columns
        if column not in excluded
    ]


def validate_data(frame: pd.DataFrame) -> dict:
    required_target = TARGET in frame.columns
    numeric = frame.select_dtypes(include="number")
    if required_target:
        raw_target = frame[TARGET]
        numeric_target = pd.to_numeric(raw_target, errors="coerce")
        target_missing = int(raw_target.isna().sum())
        target_invalid = int(
            (raw_target.notna() & (numeric_target.isna() | ~numeric_target.isin([0, 1]))).sum()
        )
        target_classes = sorted(numeric_target.dropna().unique().tolist())
    else:
        target_missing = None
        target_invalid = None
        target_classes = []

    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_present": required_target,
        "target_missing": target_missing,
        "target_invalid": target_invalid,
        "target_classes": target_classes,
        "numeric_columns": int(numeric.shape[1]),
    }
