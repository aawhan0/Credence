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
        def generate_content(self, *, model, contents):
            captured["model"] = model
            captured["contents"] = contents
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
        {"records": 120, "defaults": 40, "default_rate_percent": 33.33},
    )

    assert answer.startswith("Observed defaults")
    assert captured["model"] == "gemini-3.8-flash"
    assert "records" in captured["contents"]
    assert "Explain the observed rate." in captured["contents"]
    assert "customer_001" not in captured["contents"]
