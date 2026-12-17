from io import StringIO

from src.data import TARGET, load_uploaded_csv, validate_data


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
            features=pd.DataFrame({" AGE ": [25, 41]}),
            targets=pd.DataFrame({"original_target_name": [0, 1]}),
        )
    )
    fake_module = types.ModuleType("ucimlrepo")
    fake_module.fetch_ucirepo = lambda id: fake_dataset
    monkeypatch.setitem(sys.modules, "ucimlrepo", fake_module)

    from src.data import load_uci_dataset

    bundle = load_uci_dataset()

    assert bundle.source == "UCI Default of Credit Card Clients"
    assert list(bundle.frame.columns) == ["AGE", TARGET]
    assert bundle.frame[TARGET].tolist() == [0, 1]


def test_load_uploaded_csv_rejects_missing_target():
    source = NamedStringIO("AGE,INCOME\\n25,50000\\n")

    import pytest

    with pytest.raises(ValueError, match="must contain target column"):
        load_uploaded_csv(source)
