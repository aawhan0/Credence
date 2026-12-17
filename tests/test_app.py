from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_dataset_or_api_credentials():
    app = AppTest.from_file("app.py").run()

    assert not app.exception
