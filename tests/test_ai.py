import pytest

from src.ai import ask_gemini


def test_ai_analyst_requires_key_before_calling_external_service(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        ask_gemini("Summarize the portfolio.", {"records": 10})
