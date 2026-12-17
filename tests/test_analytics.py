import pandas as pd
import pytest

from src.analytics import default_by_segment, portfolio_summary, run_duckdb_summary
from src.data import TARGET


def sample_frame():
    return pd.DataFrame({
        "SEGMENT": ["A", "A", "B", "B"],
        TARGET: [0, 1, 1, None],
    })


def test_portfolio_summary_excludes_unlabelled_rows_from_default_rate():
    result = portfolio_summary(sample_frame())

    assert result["records"] == 4
    assert result["labelled_records"] == 3
    assert result["unlabelled_records"] == 1
    assert result["defaults"] == 2
    assert result["non_defaults"] == 1
    assert result["default_rate"] == pytest.approx(2 / 3)


def test_default_by_segment_uses_only_valid_labels():
    result = default_by_segment(sample_frame(), "SEGMENT").set_index("SEGMENT")

    assert result.loc["A", "customers"] == 2
    assert result.loc["A", "default_rate"] == pytest.approx(50.0)
    assert result.loc["B", "customers"] == 1
    assert result.loc["B", "default_rate"] == pytest.approx(100.0)


def test_duckdb_summary_returns_record_and_labelled_counts():
    result = run_duckdb_summary(sample_frame()).iloc[0]

    assert result["records"] == 4
    assert result["labelled_customers"] == 3
    assert result["defaults"] == 2
    assert result["default_rate_pct"] == pytest.approx(66.67)


def test_portfolio_summary_returns_no_rate_when_there_are_no_valid_labels():
    frame = pd.DataFrame({TARGET: [None, "unknown", 2]})

    result = portfolio_summary(frame)

    assert result["labelled_records"] == 0
    assert result["unlabelled_records"] == 3
    assert result["default_rate"] is None
