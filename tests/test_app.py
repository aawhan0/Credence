from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_dataset_or_api_credentials():
    app_file = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_file).run()

    assert not app.exception
