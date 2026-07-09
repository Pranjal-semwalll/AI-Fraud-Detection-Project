"""
utils.py
--------
Shared helper functions for loading and validating transaction data.
"""

import pandas as pd

# Columns the rest of the pipeline expects to be present (case-sensitive).
# Only "Amount" is strictly required for the anomaly detector to run;
# the rest enable extra features / UI panels when available.
REQUIRED_COLUMNS = ["Amount"]
EXPECTED_COLUMNS = ["TransactionID", "Amount", "Time", "Location", "Merchant"]


def load_data(file_path):
    """
    Load transaction data from a CSV file path.

    Returns an empty DataFrame (rather than raising) on failure so the
    calling Streamlit app can show a friendly error instead of crashing.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()


def validate_transactions_df(df):
    """
    Sanity-check a transactions DataFrame before it is used for anomaly
    detection or display.

    Returns
    -------
    (is_valid, message) : tuple[bool, str]
        is_valid is False only if a hard-required column is missing or the
        DataFrame is empty. `message` is empty on success, otherwise a
        human-readable explanation suitable for st.error()/st.warning().
    """
    if df is None or df.empty:
        return False, "The dataset is empty."

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        return False, f"Missing required column(s): {', '.join(missing_required)}."

    if not pd.api.types.is_numeric_dtype(df["Amount"]):
        return False, "The 'Amount' column must contain numeric values."

    return True, ""


def ensure_transaction_id(df):
    """Add a TransactionID column (1-indexed) if one isn't already present."""
    if "TransactionID" not in df.columns:
        df = df.copy()
        df.insert(0, "TransactionID", range(1, len(df) + 1))
    return df


def parse_time_column(df, column="Time"):
    """
    Best-effort parse of a datetime column. Returns the df unchanged (with
    the column left as-is) if parsing fails, so callers should always check
    the resulting dtype before relying on .dt accessors.
    """
    if column not in df.columns:
        return df
    df = df.copy()
    parsed = pd.to_datetime(df[column], errors="coerce")
    # Only commit the parsed version if it didn't blow up the whole column
    if parsed.notna().sum() > 0:
        df[column] = parsed
    return df


def summarize_transactions(df):
    """Return a small dict of headline stats used by the dashboard + PDF report."""
    summary = {
        "total_transactions": int(len(df)),
        "total_amount": float(df["Amount"].sum()) if "Amount" in df.columns else None,
        "average_amount": float(df["Amount"].mean()) if "Amount" in df.columns else None,
        "min_amount": float(df["Amount"].min()) if "Amount" in df.columns else None,
        "max_amount": float(df["Amount"].max()) if "Amount" in df.columns else None,
    }
    if "is_anomaly" in df.columns:
        summary["anomalies_detected"] = int(df["is_anomaly"].sum())
        summary["anomaly_rate_pct"] = round(100 * df["is_anomaly"].mean(), 2)
    return summary
