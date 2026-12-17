from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

TARGET = "default.payment.next.month"


@dataclass
class DataBundle:
    frame: pd.DataFrame
    source: str


def load_uci_dataset() -> DataBundle:
    """Fetch the public UCI credit-default dataset."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=350)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    target = targets.iloc[:, 0].rename(TARGET)
    frame = pd.concat([features, target], axis=1)
    frame.columns = [str(c).strip() for c in frame.columns]
    return DataBundle(frame=frame, source="UCI Default of Credit Card Clients")


def load_uploaded_csv(uploaded_file) -> DataBundle:
    frame = pd.read_csv(uploaded_file)
    frame.columns = [str(c).strip() for c in frame.columns]
    if TARGET not in frame.columns:
        raise ValueError(f"CSV must contain target column: {TARGET}")
    return DataBundle(frame=frame, source=uploaded_file.name)


def validate_data(frame: pd.DataFrame) -> dict:
    required_target = TARGET in frame.columns
    numeric = frame.select_dtypes(include="number")
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_present": required_target,
        "target_missing": int(frame[TARGET].isna().sum()) if required_target else None,
        "numeric_columns": int(numeric.shape[1]),
    }
