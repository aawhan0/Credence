from __future__ import annotations

import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.data import (
    TARGET, UCI_CATEGORICAL_COLUMNS, load_uci_dataset, load_uploaded_csv,
    missing_value_summary, numeric_measurement_columns, validate_data,
)
from src.analytics import portfolio_summary, default_by_segment, run_duckdb_summary
from src.modeling import train_model
from src.ai import ask_gemini

load_dotenv()

st.set_page_config(page_title="Credence | Credit Risk Intelligence", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: rgba(120,120,120,.06); padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.title("Credence")
st.caption("Financial intelligence · Credit portfolio analytics")

with st.sidebar:
    st.header("Data workspace")
    st.write("Choose a source to begin.")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    load_demo = st.button("Load UCI credit-default dataset", type="primary", use_container_width=True)
    st.divider()
    st.caption("The UCI dataset is public historical data. Uploaded data stays in this local app session.")

if "frame" not in st.session_state:
    st.session_state.frame = None
if "source" not in st.session_state:
    st.session_state.source = None
if "uploaded_key" not in st.session_state:
    st.session_state.uploaded_key = None

if uploaded is None:
    st.session_state.uploaded_key = None
else:
    upload_key = (
        uploaded.name,
        hashlib.sha256(uploaded.getvalue()).hexdigest(),
    )
    if upload_key != st.session_state.uploaded_key:
        st.session_state.uploaded_key = upload_key
        st.session_state.frame = None
        st.session_state.source = None
        st.session_state.pop("model_result", None)
        try:
            uploaded.seek(0)
            bundle = load_uploaded_csv(uploaded)
            st.session_state.frame = bundle.frame
            st.session_state.source = bundle.source
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")

if load_demo:
    st.session_state.frame = None
    st.session_state.source = None
    st.session_state.pop("model_result", None)
    with st.spinner("Downloading the UCI dataset..."):
        try:
            bundle = load_uci_dataset()
            st.session_state.frame = bundle.frame
            st.session_state.source = bundle.source
            st.session_state.pop("model_result", None)
        except Exception as exc:
            st.error(f"Dataset download failed: {exc}")

frame = st.session_state.frame
if frame is None:
    st.info("Load the UCI dataset or upload a CSV to open the analytics workspace.")
    st.markdown("""
    **What this MVP includes**
    - Portfolio overview and segment-level default analysis
    - Data quality checks and DuckDB aggregation
    - Baseline credit-default classification
    - Optional Gemini-powered business explanations
    """)
    st.stop()

if TARGET not in frame.columns:
    st.error(f"Required target column '{TARGET}' was not found.")
    st.stop()

checks = validate_data(frame)
summary = portfolio_summary(frame)
st.caption(f"Data source: **{st.session_state.source}** · {len(frame):,} rows")
if summary["unlabelled_records"]:
    st.warning(
        f"{summary['unlabelled_records']:,} row(s) have missing or invalid target labels. "
        "They are excluded from default-rate calculations and model training."
    )

overview, quality, model_tab, ai_tab = st.tabs([
    "Portfolio overview", "Data quality & SQL", "Risk model", "AI analyst"
])

with overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{summary['records']:,}")
    c2.metric("Observed defaults", f"{summary['defaults']:,}")
    default_rate_display = (
        f"{summary['default_rate']:.1%}"
        if summary["default_rate"] is not None
        else "N/A"
    )
    c3.metric("Default rate", default_rate_display)
    c4.metric("Non-defaults", f"{summary['non_defaults']:,}")
    portfolio_export = pd.DataFrame([{
        "source": st.session_state.source,
        **summary,
    }]).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download aggregate portfolio summary",
        data=portfolio_export,
        file_name="credence_portfolio_summary.csv",
        mime="text/csv",
    )
    st.caption(
        f"Default rate is calculated on {summary['labelled_records']:,} valid labelled records; "
        f"{summary['unlabelled_records']:,} rows are excluded."
    )

    left, right = st.columns(2)
    with left:
        target_values = pd.to_numeric(frame[TARGET], errors="coerce")
        outcomes = target_values.map({0: "No default", 1: "Default"}).fillna("Missing / invalid")
        counts = outcomes.value_counts(dropna=False).rename_axis("Outcome").reset_index(name="Customers")
        fig = px.pie(counts, names="Outcome", values="Customers", hole=.55,
                     title="Observed payment-default distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        segment_candidates = [
            c for c in ["PAY_0", "EDUCATION", "MARRIAGE", "SEX", "AGE"]
            if c in frame.columns
        ]
        if segment_candidates:
            segment = st.selectbox("Explore default rate by", segment_candidates)
            if segment == "PAY_0":
                st.caption(
                    "PAY_0 is the latest repayment-status code in this historical dataset "
                    "(September 2005); categories are shown as supplied by UCI."
                )
            grouped = default_by_segment(frame, segment)
            if not grouped.empty:
                fig = px.bar(grouped, x=segment, y="default_rate", hover_data=["customers"],
                             title=f"Default rate by {segment}",
                             labels={"default_rate": "Default rate (%)"})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No valid target labels are available for this segment.")
        else:
            st.write("No standard demographic segment columns found in this uploaded dataset.")

    st.subheader("Dataset preview")
    st.dataframe(frame.head(12), use_container_width=True, hide_index=True)

with quality:
    st.subheader("Data quality checks")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Missing cells", f"{checks['missing_cells']:,}")
    q2.metric("Exact duplicate rows", f"{checks['duplicate_rows']:,}")
    q3.metric("Columns", checks["columns"])
    q4.metric("Missing target", checks["target_missing"] if checks["target_missing"] is not None else "N/A")
    q5.metric("Invalid target", checks["target_invalid"] if checks["target_invalid"] is not None else "N/A")

    missing = missing_value_summary(frame)
    missing = missing[missing["missing"] > 0].sort_values("missing", ascending=False)
    if missing.empty:
        st.success("No missing values found in this dataset.")
    else:
        st.dataframe(missing, use_container_width=True, hide_index=True)

    st.caption(
        "Exact duplicates are reported, not removed automatically. Their interpretation depends "
        "on whether the source includes a unique customer identifier."
    )

    st.subheader("Column profile")
    profile = pd.DataFrame({
        "column": frame.columns,
        "data_type": [str(dtype) for dtype in frame.dtypes],
        "non_null": frame.notna().sum().values,
        "missing": frame.isna().sum().values,
        "distinct": frame.nunique(dropna=True).values,
    })
    st.dataframe(profile, use_container_width=True, hide_index=True)

    numeric_columns = numeric_measurement_columns(frame)
    if numeric_columns:
        st.subheader("Numeric distributions")
        selected_numeric = st.selectbox("Choose a numeric field", numeric_columns)
        fig = px.histogram(
            frame,
            x=selected_numeric,
            nbins=40,
            title=f"Distribution of {selected_numeric}",
        )
        st.plotly_chart(fig, use_container_width=True)

    correlation_columns = numeric_columns.copy()
    if TARGET in frame.columns and pd.api.types.is_numeric_dtype(frame[TARGET]):
        correlation_columns.append(TARGET)
    correlation_data = frame[correlation_columns]
    if correlation_data.shape[1] >= 2:
        st.subheader("Numeric measurement correlation matrix")
        correlation = correlation_data.corr(numeric_only=True)
        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            zmin=-1,
            zmax=1,
            title="Pairwise numeric correlations",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Coded categorical fields are excluded from this Pearson correlation matrix. "
            "The binary target is included for exploratory comparison. Correlation does not establish causation."
        )

    st.subheader("DuckDB portfolio query")
    st.caption("Fixed aggregate query; no user-generated SQL is executed.")
    try:
        st.dataframe(run_duckdb_summary(frame), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"DuckDB query failed: {exc}")

with model_tab:
    st.subheader("Credit-default prediction")
    st.warning(
        "Educational baseline only—not suitable for real lending or customer-level decisions. "
        "The source includes demographic fields; this model has not been fairness-audited."
    )
    model_name = st.selectbox("Model", ["Logistic Regression", "Random Forest"])
    if st.button("Train and evaluate model", type="primary"):
        with st.spinner("Training model and evaluating held-out data..."):
            try:
                st.session_state.model_result = train_model(frame, model_name)
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
                st.session_state.pop("model_result", None)
    result = st.session_state.get("model_result")
    if result and result.get("model_name") != model_name:
        result = None
        st.info("Model selection changed. Train the selected model to display its evaluation results.")
    if result:
        st.caption(
            f"{result['model_name']} · held-out test records: {result['test_size']:,} · "
            f"validation records: {result['validation_size']:,}"
        )
        st.info(
            f"Operating threshold: {result['selected_threshold']:.2f} "
            f"(selected on validation data by highest F1; test data was not used to select it)."
        )

        metric_items = list(result["metrics"].items())
        for row_start in range(0, len(metric_items), 4):
            metric_cols = st.columns(4)
            for col, (name, value) in zip(metric_cols, metric_items[row_start:row_start + 4]):
                col.metric(name, f"{value:.3f}")

        st.caption(
            f"Majority-class baseline accuracy on this test split: "
            f"{result['majority_baseline_accuracy']:.3f}. "
            "Compare this with balanced accuracy, recall and PR-AUC—not accuracy alone."
        )

        st.subheader("Validation threshold analysis")
        st.caption(
            "Each row is evaluated on the validation partition. The selected row maximizes F1; "
            "the final metrics above are then calculated once on the untouched test partition."
        )
        threshold_display = result["threshold_analysis"].rename(columns={
            "threshold": "Threshold",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "specificity": "Specificity",
            "balanced_accuracy": "Balanced accuracy",
            "selected": "Selected",
        })
        st.dataframe(
            threshold_display.style.format({
                "Threshold": "{:.2f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1": "{:.3f}",
                "Specificity": "{:.3f}",
                "Balanced accuracy": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        threshold_chart_data = result["threshold_analysis"].melt(
            id_vars=["threshold", "selected"],
            value_vars=["precision", "recall", "f1", "specificity"],
            var_name="metric",
            value_name="score",
        )
        threshold_fig = px.line(
            threshold_chart_data,
            x="threshold",
            y="score",
            color="metric",
            markers=True,
            title="Validation metrics across classification thresholds",
        )
        st.plotly_chart(threshold_fig, use_container_width=True)

        cm = result["confusion_matrix"]
        cm_frame = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"])
        st.subheader("Confusion matrix · untouched test set")
        st.dataframe(cm_frame, use_container_width=False)

        importance = result.get("feature_importance")
        if importance is not None and not importance.empty:
            st.subheader("Top model signals")
            st.caption(
                "Relative signal strength within this fitted model. These associations are not causal "
                "and must not be treated as lending rules."
            )
            fig = px.bar(
                importance.sort_values("importance", ascending=True),
                x="importance",
                y="feature",
                orientation="h",
                title="Top 20 features by model signal strength",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.caption("Use precision, recall and ROC-AUC alongside accuracy; the target classes are imbalanced.")

with ai_tab:
    st.subheader("Ask the AI business analyst")
    st.write("Gemini receives your question and aggregate portfolio metrics only—not individual customer rows.")
    question = st.text_area(
        "Your question",
        placeholder="What does the observed default rate tell us, and what should an analyst investigate next?"
    )
    if st.button("Generate explanation", disabled=not question.strip()):
        context = {
            **summary,
            "default_rate_percent": (
                round(summary["default_rate"] * 100, 2)
                if summary["default_rate"] is not None
                else None
            ),
            "source": st.session_state.source,
            "available_columns": list(frame.columns),
        }
        with st.spinner("Generating a grounded explanation..."):
            try:
                st.markdown(ask_gemini(question, context))
            except Exception as exc:
                st.error(str(exc))

st.divider()
st.caption("Credence MVP · Local-first analytics · Results depend on the selected dataset and validation choices.")
