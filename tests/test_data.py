from io import StringIO

from src.data import (
    TARGET, load_uploaded_csv, missing_value_summary,
    numeric_measurement_columns, validate_data,
)


class NamedStringIO(StringIO):
    name = "sample.csv"


def test_load_uploaded_csv_trims_column_names_and_requires_target():
    source = NamedStringIO(f" AGE ,{TARGET} \n25,0\n41,1\n")
    bundle = load_uploaded_csv(source)

    assert bundle.source == "sample.csv"
    assert list(bundle.frame.columns) == ["AGE", TARGET]
    assert len(bundle.frame) == 2


def test_validate_data_reports_missing_and_invalid_target_labels():
    frame = __import__("pandas").DataFrame({
        TARGET: [0, 1, None, "unknown", 2],
        "AGE": [25, 36, 42, 29, 50],
    })

    result = validate_data(frame)

    assert result["rows"] == 5
    assert result["target_missing"] == 1
    assert result["target_invalid"] == 2
    assert result["target_classes"] == [0.0, 1.0, 2.0]


def test_load_uci_dataset_renames_first_target_column(monkeypatch):
    import sys
    import types
    import pandas as pd

    fake_dataset = types.SimpleNamespace(
        data=types.SimpleNamespace(
            features=pd.DataFrame({
                "X1": [50000, 100000],
                "X2": [1, 2],
                "X3": [2, 1],
                "X4": [1, 2],
                "X5": [25, 41],
                "X6": [0, -1],
                "X7": [1, 0],
            }),
            targets=pd.DataFrame({"original_target_name": [0, 1]}),
        )
    )
    fake_module = types.ModuleType("ucimlrepo")
    fake_module.fetch_ucirepo = lambda id: fake_dataset
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_module)

    from src.data import load_uci_dataset

    bundle = load_uci_dataset()

    assert bundle.source == "UCI Default of Credit Card Clients"
    assert list(bundle.frame.columns) == [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE",
        "AGE", "PAY_0", "PAY_2", TARGET,
    ]
    assert bundle.frame[TARGET].tolist() == [0, 1]


def test_load_uploaded_csv_rejects_missing_target():
    source = NamedStringIO("AGE,INCOME\n25,50000\n")

    import pytest

    with pytest.raises(ValueError, match="must contain target column"):
        load_uploaded_csv(source)



def test_missing_value_summary_uses_column_and_missing_headers():
    import pandas as pd

    frame = pd.DataFrame({"AGE": [25, None], "LIMIT_BAL": [1000, None]})

    result = missing_value_summary(frame)

    assert list(result.columns) == ["column", "missing"]
    assert result.set_index("column")["missing"].to_dict() == {
        "AGE": 1,
        "LIMIT_BAL": 1,
    }



def test_numeric_measurement_columns_excludes_coded_categories_id_and_target():
    import pandas as pd

    frame = pd.DataFrame({
        "LIMIT_BAL": [1000, 2000],
        "AGE": [25, 42],
        "SEX": [1, 2],
        "EDUCATION": [2, 3],
        "PAY_0": [0, -1],
        "ID": [101, 102],
        TARGET: [0, 1],
    })

    assert numeric_measurement_columns(frame) == ["LIMIT_BAL", "AGE"]
