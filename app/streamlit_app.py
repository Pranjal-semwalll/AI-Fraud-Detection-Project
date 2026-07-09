"""
streamlit_app.py
-----------------
AI-Based Financial Fraud Detector -- main Streamlit application.

Pipeline: load data -> engineer features & run IsolationForest
(src/anomaly_detection.py) -> let the user filter/sort/inspect transactions
-> generate an on-demand, plain-language risk explanation via the Gemini
API (src/gemini_integration.py) -> export a PDF summary report.
"""

import os
import sys

import pandas as pd
import streamlit as st
from fpdf import FPDF

# -------------------------------------------------------------------------
# Make src/ importable regardless of where streamlit is launched from.
# -------------------------------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

st.set_page_config(page_title="AI-Based Fraud Detector", layout="wide", page_icon="💰")

from anomaly_detection import DEFAULT_CONTAMINATION, detect_anomalies  # noqa: E402
from gemini_integration import get_explanation  # noqa: E402
from utils import load_data, summarize_transactions, validate_transactions_df  # noqa: E402


@st.cache_data(show_spinner=False)
def _cached_load_sample(path):
    return load_data(path)


@st.cache_data(show_spinner="Running anomaly detection...")
def _cached_detect_anomalies(df, contamination):
    return detect_anomalies(df, contamination=contamination)


# -------------------------------------------------------------------------
# Light styling
# -------------------------------------------------------------------------
st.markdown(
    """
    <style>
    h1, h2, h3, h4 { color: #1f2937; }
    .stMarkdown p { font-size: 16px; line-height: 1.5; }
    div[data-testid="stMetricValue"] { font-size: 28px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------------
# Session state
# -------------------------------------------------------------------------
defaults = {
    "proceed": False,
    "gemini_explanation": None,
    "explained_transaction_id": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

# -------------------------------------------------------------------------
# About section (shown until the user proceeds)
# -------------------------------------------------------------------------
if not st.session_state.proceed:
    st.title("💰 AI-Based Financial Fraud Detector")
    st.markdown(
        """
        ## About This Tool
        This tool analyzes financial transactions and flags unusual activity
        that may indicate fraud, using an unsupervised machine learning model
        plus an LLM-generated, plain-language explanation for any transaction
        you want to dig into.

        **Key Features**
        - **Automated Anomaly Detection** -- an IsolationForest model trained
          on engineered transaction features (amount, time-of-day, merchant
          and location rarity) flags suspicious transactions, with a 0-100
          risk score for ranking.
        - **Gemini AI Integration** -- generates a clear, on-demand
          explanation of *why* a selected transaction looks risky (or not).
        - **Data Flexibility** -- use the bundled sample data or upload your
          own CSV (must include at least an `Amount` column).
        - **Interactive Filtering & Sorting** -- slice transactions by
          amount range and anomaly status.
        - **PDF Report Export** -- download a summary report of the analysis.

        This tool is for educational / demonstration purposes and is **not**
        a production fraud-detection system.
        """
    )
    st.markdown("---")

# -------------------------------------------------------------------------
# Sidebar: data source
# -------------------------------------------------------------------------
st.sidebar.subheader("📁 Data Source")
data_option = st.sidebar.radio("Select Data Source", options=["Use Sample Data", "Upload CSV File"])

uploaded_file = None
if data_option == "Upload CSV File":
    uploaded_file = st.sidebar.file_uploader("Upload your transaction CSV", type=["csv"])

ready_to_proceed = data_option == "Use Sample Data" or uploaded_file is not None
if ready_to_proceed:
    if st.sidebar.button("Proceed", type="primary"):
        st.session_state.proceed = True
else:
    st.sidebar.info("Please upload your CSV file to proceed.")

if not st.session_state.proceed:
    st.info("👈 Select a data source and click **Proceed** from the sidebar to begin.")
    st.stop()

# -------------------------------------------------------------------------
# Load data
# -------------------------------------------------------------------------
if data_option == "Upload CSV File":
    if uploaded_file is None:
        st.warning("⚠️ Please upload a CSV file to proceed.")
        st.stop()
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ File uploaded successfully!")
else:
    sample_path = os.path.join(ROOT_DIR, "data", "transactions.csv")
    df = _cached_load_sample(sample_path)
    st.sidebar.info("💡 Using bundled sample transactions.csv")

is_valid, error_message = validate_transactions_df(df)
if not is_valid:
    st.error(f"❌ {error_message}")
    st.stop()

# -------------------------------------------------------------------------
# Sidebar: model settings + run detection
# -------------------------------------------------------------------------
st.sidebar.subheader("⚙️ Model Settings")
contamination = st.sidebar.slider(
    "Expected anomaly rate",
    min_value=0.01,
    max_value=0.25,
    value=DEFAULT_CONTAMINATION,
    step=0.01,
    help="IsolationForest's `contamination` parameter: the expected proportion "
    "of transactions that are anomalous. Raise it if you think fraud is more "
    "common in this dataset, lower it if you want fewer, higher-confidence flags.",
)

with st.spinner("Running anomaly detection..."):
    df = _cached_detect_anomalies(df, contamination)

# -------------------------------------------------------------------------
# Headline metrics
# -------------------------------------------------------------------------
summary = summarize_transactions(df)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Transactions", f"{summary['total_transactions']:,}")
m2.metric("Anomalies Flagged", f"{summary.get('anomalies_detected', 0):,}")
m3.metric("Anomaly Rate", f"{summary.get('anomaly_rate_pct', 0):.1f}%")
m4.metric("Total Amount", f"${summary['total_amount']:,.2f}")

st.markdown("---")

# -------------------------------------------------------------------------
# Sidebar: filters (applied live, no extra button required)
# -------------------------------------------------------------------------
st.sidebar.subheader("🔍 Filter & Sort")
min_amt = st.sidebar.number_input("Minimum Amount", min_value=0.0, value=float(df["Amount"].min()))
max_amt = st.sidebar.number_input("Maximum Amount", min_value=0.0, value=float(df["Amount"].max()))
show_anomalies_only = st.sidebar.checkbox("Show Anomalies Only", value=False)

filtered_df = df[(df["Amount"] >= min_amt) & (df["Amount"] <= max_amt)]
if show_anomalies_only:
    filtered_df = filtered_df[filtered_df["is_anomaly"]]

if filtered_df.empty:
    st.sidebar.warning("No data matches the filter criteria.")
else:
    sort_options = list(filtered_df.columns)
    default_sort_idx = sort_options.index("anomaly_score") if "anomaly_score" in sort_options else 0
    sort_column = st.sidebar.selectbox("Sort By", options=sort_options, index=default_sort_idx)
    sort_order = st.sidebar.radio("Sort Order", options=["Descending", "Ascending"])
    filtered_df = filtered_df.sort_values(by=sort_column, ascending=(sort_order == "Ascending"))

# -------------------------------------------------------------------------
# Dashboard charts
# -------------------------------------------------------------------------
st.subheader("📊 Overview")
chart_col1, chart_col2 = st.columns(2)
with chart_col1:
    st.caption("Transaction amount distribution")
    st.bar_chart(df["Amount"].value_counts(bins=20).sort_index())
with chart_col2:
    st.caption("Risk score distribution")
    st.bar_chart(df["anomaly_score"].value_counts(bins=20).sort_index())

# -------------------------------------------------------------------------
# Filtered transaction table
# -------------------------------------------------------------------------
st.subheader("📋 Filtered Transaction Data")
st.dataframe(filtered_df, use_container_width=True)
st.download_button(
    "⬇️ Download filtered data as CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="filtered_transactions.csv",
    mime="text/csv",
)

# -------------------------------------------------------------------------
# Detailed transaction view + Gemini explanation
# -------------------------------------------------------------------------
st.subheader("🔎 Detailed Transaction View")

if filtered_df.empty:
    st.info("No transactions available for detailed view.")
else:
    id_col = "TransactionID" if "TransactionID" in filtered_df.columns else None
    transaction_ids = (
        filtered_df[id_col].astype(str) if id_col else filtered_df.index.astype(str)
    )
    selected_id = st.selectbox("Select Transaction ID", options=transaction_ids)

    if id_col:
        selected_row = filtered_df[filtered_df[id_col].astype(str) == selected_id].iloc[0]
    else:
        selected_row = filtered_df.loc[int(selected_id)]

    detail_col, badge_col = st.columns([3, 1])
    with detail_col:
        st.markdown("**Transaction Details:**")
        st.json(selected_row.to_dict())
    with badge_col:
        if bool(selected_row.get("is_anomaly", False)):
            st.error(f"⚠️ Flagged\nRisk score: {selected_row.get('anomaly_score', 0):.1f}/100")
        else:
            st.success(f"✅ Normal\nRisk score: {selected_row.get('anomaly_score', 0):.1f}/100")

    if st.button("🤖 Generate Gemini Explanation"):
        with st.spinner("Gemini is analyzing the transaction..."):
            explanation = get_explanation(selected_row)
        st.session_state.gemini_explanation = explanation
        st.session_state.explained_transaction_id = selected_id

    if (
        st.session_state.gemini_explanation
        and st.session_state.explained_transaction_id == selected_id
    ):
        st.markdown("**Gemini Explanation:**")
        st.markdown(st.session_state.gemini_explanation)

# -------------------------------------------------------------------------
# PDF report
# -------------------------------------------------------------------------
st.markdown("---")
st.subheader("📄 Generate Report")


def _build_pdf_report(df, explanation_text, explanation_transaction_id):
    class Report(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 16)
            self.cell(0, 10, "Fraud Detection Report", border=0, new_x="LMARGIN", new_y="NEXT", align="C")
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

    pdf = Report()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    summary = summarize_transactions(df)
    pdf.cell(0, 8, f"Total Transactions: {summary['total_transactions']}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Anomalies Detected: {summary.get('anomalies_detected', 0)}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Anomaly Rate: {summary.get('anomaly_rate_pct', 0):.2f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Minimum Amount: ${summary['min_amount']:.2f}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Maximum Amount: ${summary['max_amount']:.2f}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Average Amount: ${summary['average_amount']:.2f}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Top Flagged Transactions", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    top_anomalies = df[df["is_anomaly"]].sort_values("anomaly_score", ascending=False).head(10)
    if top_anomalies.empty:
        pdf.cell(0, 8, "No anomalies detected.", new_x="LMARGIN", new_y="NEXT")
    else:
        cols = [c for c in ["TransactionID", "Amount", "Time", "Location", "Merchant", "anomaly_score"] if c in top_anomalies.columns]
        for _, row in top_anomalies.iterrows():
            line = " | ".join(f"{c}: {row[c]}" for c in cols)
            pdf.multi_cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    if explanation_text:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(
            0, 8,
            f"Gemini Explanation (Transaction {explanation_transaction_id})",
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.set_font("Helvetica", size=11)
        # FPDF's core fonts only support latin-1; strip anything outside that
        # range (e.g. emoji, smart quotes) rather than crashing the export.
        safe_text = explanation_text.encode("latin-1", "ignore").decode("latin-1")
        pdf.multi_cell(0, 6, safe_text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0, 6,
        "This report was generated by an educational fraud-detection demo project. "
        "It is not a substitute for professional fraud review.",
        new_x="LMARGIN", new_y="NEXT",
    )

    return bytes(pdf.output())


if st.button("Generate PDF Report"):
    pdf_bytes = _build_pdf_report(
        df,
        st.session_state.gemini_explanation,
        st.session_state.explained_transaction_id,
    )
    st.download_button(
        label="⬇️ Download Report as PDF",
        data=pdf_bytes,
        file_name="fraud_detection_report.pdf",
        mime="application/pdf",
    )
    st.success("Report generated successfully!")

# -------------------------------------------------------------------------
# Optional: evaluation against ground truth (only present in the demo dataset)
# -------------------------------------------------------------------------
if "is_fraud" in df.columns:
    st.markdown("---")
    st.subheader("🧪 Model Evaluation (demo dataset only)")
    st.caption(
        "The bundled sample data includes a hidden ground-truth `is_fraud` label for "
        "synthetic anomalies that were deliberately injected when the dataset was generated. "
        "Real-world data won't have this -- it's included here purely so the model's "
        "precision/recall can be demonstrated for this academic project."
    )
    tp = int(((df["is_anomaly"]) & (df["is_fraud"] == 1)).sum())
    fp = int(((df["is_anomaly"]) & (df["is_fraud"] == 0)).sum())
    fn = int(((~df["is_anomaly"]) & (df["is_fraud"] == 1)).sum())
    tn = int(((~df["is_anomaly"]) & (df["is_fraud"] == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Precision", f"{precision:.2f}")
    e2.metric("Recall", f"{recall:.2f}")
    e3.metric("F1 Score", f"{f1:.2f}")
    e4.metric("True Positives", f"{tp} / {tp + fn}")

    confusion = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actually Normal", "Actually Fraud"],
        columns=["Predicted Normal", "Predicted Anomaly"],
    )
    st.caption("Confusion matrix")
    st.dataframe(confusion, use_container_width=False)
