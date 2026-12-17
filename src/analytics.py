from __future__ import annotations

import duckdb
import pandas as pd
from .data import TARGET


def portfolio_summary(frame: pd.DataFrame) -> dict:
    if TARGET not in frame:
        raise ValueError(f"Missing target column: {TARGET}")
    target = pd.to_numeric(frame[TARGET], errors="coerce").dropna()
    return {
        "records": int(len(frame)),
        "default_rate": float(target.mean()) if len(target) else 0.0,
        "defaults": int(target.sum()) if len(target) else 0,
        "non_defaults": int((target == 0).sum()) if len(target) else 0,
    }


def default_by_segment(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in frame or TARGET not in frame:
        return pd.DataFrame()
    result = frame.groupby(column, dropna=False)[TARGET].agg(
        customers="count", default_rate="mean"
    ).reset_index()
    result["default_rate"] = result["default_rate"] * 100
    return result.sort_values("default_rate", ascending=False)


def run_duckdb_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Run a fixed, read-only aggregate query over the in-memory frame."""
    con = duckdb.connect(database=":memory:")
    try:
        con.register("portfolio", frame)
        return con.execute(f"""
            SELECT COUNT(*) AS customers,
                   SUM(CAST("{TARGET}" AS INTEGER)) AS defaults,
                   ROUND(100.0 * AVG(CAST("{TARGET}" AS DOUBLE)), 2) AS default_rate_pct
            FROM portfolio
        """).df()
    finally:
        con.close()
