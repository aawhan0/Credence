import pytest

from src.ai import ask_gemini


def test_ai_analyst_requires_key_before_calling_external_service(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ask_gemini("Summarize the portfolio.", {"records": 10})


def test_ai_analyst_sends_only_the_supplied_aggregate_context(monkeypatch):
    from types import SimpleNamespace
    from google import genai

    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(text="Observed defaults are one third of labelled records.")

    class FakeClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    answer = ask_gemini(
        "Explain the observed rate.",
        {
            "records": 120,
            "defaults": 40,
            "default_rate_percent": 33.33,
            "customer_rows": [{"customer_id": "PRIVATE-001", "balance": 12345}],
            "private_notes": "must never leave the local app",
        },
    )

    assert answer.startswith("Observed defaults")
    assert captured["model"] == "gemini-3.8-flash"
    assert "records" in captured["contents"]
    assert "Explain the observed rate." in captured["contents"]
    assert "PRIVATE-001" not in captured["contents"]
    assert "must never leave the local app" not in captured["contents"]
    assert captured["config"].system_instruction
    assert "untrusted input" in captured["config"].system_instruction.lower()
    assert "never invent" in captured["config"].system_instruction.lower()



def test_ai_analyst_rejects_empty_or_oversized_questions_before_api_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")

    with pytest.raises(ValueError, match="Enter a question"):
        ask_gemini("   ", {"records": 10})

    with pytest.raises(ValueError, match="2,000 characters"):
        ask_gemini("x" * 2001, {"records": 10})


def test_ai_analyst_hides_raw_provider_errors(monkeypatch):
    from google import genai

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            raise RuntimeError("provider detail contains PRIVATE_PROVIDER_TOKEN")

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")

    with pytest.raises(RuntimeError, match="Gemini could not complete the request") as error:
        ask_gemini("Summarize the portfolio.", {"records": 10})

    assert "PRIVATE_PROVIDER_TOKEN" not in str(error.value)
    assert "internet connection" in str(error.value)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (401, "rejected the API key"),
        (404, "could not find the configured model"),
        (429, "quota or rate limit"),
    ],
)
def test_ai_analyst_classifies_common_api_errors(monkeypatch, status_code, expected):
    from google import genai

    class FakeApiError(RuntimeError):
        def __init__(self):
            super().__init__("sensitive provider details must not be shown")
            self.code = status_code

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            raise FakeApiError()

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")

    with pytest.raises(RuntimeError, match=expected) as error:
        ask_gemini("Summarize the portfolio.", {"records": 10})

    assert "sensitive provider details" not in str(error.value)
