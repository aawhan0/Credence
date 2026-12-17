from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_dataset_or_api_credentials():
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_file).run()

    assert not app.exception


def test_streamlit_app_renders_data_workspace_after_loading_dataset():
    import pandas as pd

    from src.data import TARGET

    app_file = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_file)
    app.session_state["frame"] = pd.DataFrame({
        "SEX": [1, 2, 1, 2],
        "EDUCATION": [1, 2, 3, 1],
        "MARRIAGE": [1, 2, 1, 2],
        "AGE": [25, 41, 36, 52],
        "PAY_0": [0, -1, 1, 2],
        "LIMIT_BAL": [50000, 100000, 150000, 200000],
        "BILL_AMT1": [1000, 2500, 3000, 4500],
        "PAY_AMT1": [500, 1000, 1200, 1500],
        TARGET: [0, 1, 0, 1],
    })
    app.session_state["source"] = "Unit-test dataset"

    app.run()

    assert not app.exception
