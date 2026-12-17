# Credence — acceptance checklist

Run this checklist before using the project as an interview demonstration.

## Automated checks

From the repository root:

```powershell
python -m compileall -q app.py src tests
python -m pytest -q
```

The expected test suite currently contains 24 tests. GitHub Actions runs the syntax check and test suite on pushes to `main`, pull requests to `main`, and manual workflow dispatches.

## Local application smoke test

1. Create and activate a Python 3.11 virtual environment.
2. Install `requirements.txt`.
3. Start the application with `streamlit run app.py`.
4. Load the UCI dataset. Confirm the source name and row count appear.
5. Check the portfolio summary and download the aggregate summary CSV.
6. Open Data quality & SQL. Check the missing/invalid target metrics, column profile, numeric histogram, correlation matrix, and DuckDB aggregate.
7. Train both Logistic Regression and Random Forest. Confirm the expanded test metrics, validation-only threshold table, threshold chart, confusion matrix, majority-class baseline, and model-signal chart render.
8. Upload a CSV with the required target column and repeat the core checks. Also test a CSV without the target column and confirm that a clear error is shown.\n9. After training a model, switch to a different uploaded CSV or reload the UCI dataset. Confirm the previous model result is cleared and must be retrained for the new data.

The UCI loader requires internet access. The CSV upload path can be used when the dataset download is unavailable.

## Gemini verification

Without `GEMINI_API_KEY`, the AI Analyst should show a configuration message while the rest of the app remains usable.

After creating a key in Google AI Studio, add it to the local `.env` file:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash
```

Restart Streamlit, ask a question about the aggregate portfolio results, and verify that a response is returned. Also test an unsupported age-segment question and a prompt asking the model to fabricate statistics; both should be handled without invented figures. Confirm the API wrapper sends only its allowlisted aggregate fields. Also test an invalid key, an unavailable model, quota exhaustion, and a disconnected network. The AI tab should show a concise, non-sensitive error and the rest of the analytics workspace should remain usable. Never paste the key into source code, commit `.env`, or upload confidential customer rows for this demonstration.

## Demo readiness

- [ ] All automated checks pass on the current commit.
- [ ] UCI dataset loads successfully or a prepared CSV is available.
- [ ] Both model choices train and display results.
- [ ] Aggregate CSV export works.
- [ ] Gemini response works, or the AI tab is clearly described as optional.
- [ ] No API key or private data is committed.
- [ ] Project limitations and fairness caveats are explained.
