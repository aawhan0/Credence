from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

TARGET = "default.payment.next.month"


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


def load_uci_dataset() -> DataBundle:
    """Fetch the public UCI credit-default dataset."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=350)
    features = _clean_column_names(dataset.data.features)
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
