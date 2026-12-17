from __future__ import annotations

import duckdb
import pandas as pd

from .data import TARGET


def _binary_target(frame: pd.DataFrame) -> pd.Series:
    if TARGET not in frame.columns:
        raise ValueError(f"Missing target column: {TARGET}")
    target = pd.to_numeric(frame[TARGET], errors="coerce")
    return target.where(target.isin([0, 1]))


def portfolio_summary(frame: pd.DataFrame) -> dict:
    target = _binary_target(frame).dropna()
    defaults = int((target == 1).sum())
    non_defaults = int((target == 0).sum())
    labelled_records = int(len(target))
    return {
        "records": int(len(frame)),
        "labelled_records": labelled_records,
        "unlabelled_records": int(len(frame) - labelled_records),
        "default_rate": float(defaults / labelled_records) if labelled_records else None,
        "defaults": defaults,
        "non_defaults": non_defaults,
    }


def default_by_segment(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in frame or TARGET not in frame:
        return pd.DataFrame()

    data = frame[[column]].copy()
    data["_credence_target"] = _binary_target(frame)
    data = data.dropna(subset=["_credence_target"])
    if data.empty:
        return pd.DataFrame(columns=[column, "customers", "default_rate"])

    result = data.groupby(column, dropna=False)["_credence_target"].agg(
        customers="count", default_rate="mean"
    ).reset_index()
    result["default_rate"] = result["default_rate"] * 100
    return result.sort_values("default_rate", ascending=False)


def run_duckdb_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Run a fixed, read-only aggregate query over the in-memory frame."""
    # Register only the field needed for the aggregate query, not all source columns.
    safe_frame = pd.DataFrame({"_credence_target": _binary_target(frame)})

    con = duckdb.connect(database=":memory:")
    try:
        con.register("portfolio", safe_frame)
        return con.execute("""
            SELECT COUNT(*) AS records,
                   COUNT(_credence_target) AS labelled_customers,
                   SUM(_credence_target) AS defaults,
                   ROUND(100.0 * AVG(_credence_target), 2) AS default_rate_pct
            FROM portfolio
        """).df()
    finally:
        con.close()
