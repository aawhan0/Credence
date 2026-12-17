from __future__ import annotations

import os


def ask_gemini(question: str, summary: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Gemini is not configured. Add GEMINI_API_KEY to your local .env file.")

    from google import genai

    client = genai.Client(api_key=api_key)
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    prompt = f"""
You are Credence's financial analytics explainer.
Answer using only the aggregate facts supplied below. Do not invent figures,
claim causation, make lending decisions, or infer individual customer risk.
If the facts do not answer the question, say what additional analysis is needed.
Keep the answer concise and distinguish observation from interpretation.

Aggregate dataset facts:
{summary}

User question:
{question}
"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "The model returned an empty response."
