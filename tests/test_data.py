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
