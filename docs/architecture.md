# Architecture

```text
CSV upload / UCI dataset
        |
        v
src/data.py  ----> validation summary
        |
        v
Pandas DataFrame
   |          |
   v          v
DuckDB     scikit-learn Pipeline
   |          |
   v          v
SQL KPIs   evaluation metrics
   \          /
    \        /
     Streamlit UI
         |
         v
Optional Gemini API
(aggregate context only)
```

The app runs locally through Streamlit. Gemini is optional; all non-AI features work without an API key. Secrets are loaded from a local `.env` file, which is excluded from Git.
