"""
anomaly_detection.py
---------------------
Unsupervised fraud/anomaly detection for credit-card-style transaction data.

Approach
--------
We use scikit-learn's IsolationForest, an unsupervised tree-ensemble model
that isolates observations by recursively partitioning the feature space.
Points that are "few and different" (e.g. unusually large amounts, odd
hours) require fewer splits to isolate, and therefore receive a lower
(more anomalous) score. This is a good fit for fraud detection because:

  * We rarely have reliable fraud labels for every transaction, so a
    supervised classifier isn't an option in most real deployments.
  * IsolationForest scales well and needs no distributional assumptions.

Feature engineering
--------------------
Rather than feeding raw columns straight into the model (the original
version of this module even included `TransactionID`, an arbitrary row
identifier, as a "feature" -- a bug that actively hurt detection quality),
we derive a small set of signals that are actually informative for fraud:

  * `log_amount`            - log1p(Amount); compresses the long right tail
                               typical of monetary amounts.
  * `amount_zscore`         - how many standard deviations Amount is from
                               the dataset mean.
  * `hour`, `is_night`      - hour-of-day extracted from `Time` (if present)
                               and a flag for unusual hours (12am-5am).
  * `dayofweek`             - day-of-week extracted from `Time` (if present).
  * `merchant_freq`         - how common this merchant is in the dataset
                               (rare merchants are mildly more suspicious).
  * `location_freq`         - same idea, for transaction location.

Any of these are silently skipped if the source column isn't present, so
this module works on minimal CSVs (Amount only) as well as richer ones.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DEFAULT_CONTAMINATION = 0.05
NIGHT_HOURS = set(range(0, 6))  # 12am - 5:59am


def _engineer_features(df):
    """Build the numeric feature matrix used by the model. Never mutates df."""
    features = pd.DataFrame(index=df.index)

    # --- Amount-based features -------------------------------------------------
    amount = df["Amount"].astype(float)
    features["log_amount"] = np.log1p(amount.clip(lower=0))
    std = amount.std(ddof=0)
    features["amount_zscore"] = 0.0 if std == 0 or pd.isna(std) else (amount - amount.mean()) / std

    # --- Time-based features ----------------------------------------------------
    if "Time" in df.columns:
        parsed_time = pd.to_datetime(df["Time"], errors="coerce")
        if parsed_time.notna().sum() > 0:
            features["hour"] = parsed_time.dt.hour.fillna(parsed_time.dt.hour.median())
            features["is_night"] = features["hour"].isin(NIGHT_HOURS).astype(int)
            features["dayofweek"] = parsed_time.dt.dayofweek.fillna(0)

    # --- Categorical frequency features -----------------------------------------
    for col, out_name in [("Merchant", "merchant_freq"), ("Location", "location_freq")]:
        if col in df.columns:
            freq = df[col].value_counts(normalize=True)
            features[out_name] = df[col].map(freq).fillna(freq.min() if len(freq) else 0.0)

    # Fall back to any other genuinely numeric columns the caller might have
    # (excluding identifiers and anything we've already derived from).
    ignore_cols = {"TransactionID", "Amount", "is_anomaly", "anomaly_score", "is_fraud"}
    for col in df.select_dtypes(include=["float64", "int64"]).columns:
        if col not in ignore_cols and col not in features.columns:
            features[col] = df[col]

    return features.fillna(0.0)


def detect_anomalies(df, contamination=DEFAULT_CONTAMINATION, random_state=42):
    """
    Detect anomalous transactions using an IsolationForest fit on engineered
    features (NOT raw identifier columns).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain an 'Amount' column. 'Time', 'Merchant', 'Location' are
        used opportunistically if present.
    contamination : float
        Expected proportion of anomalies in the data (passed straight to
        IsolationForest). Exposed as a sidebar slider in the Streamlit app.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        A copy of `df` with two new columns:
          - 'is_anomaly'   : bool, True if flagged as anomalous
          - 'anomaly_score': float in [0, 100], higher = more suspicious
                              (this is a rescaled, sign-flipped version of
                              IsolationForest's decision_function so it's
                              intuitive to sort/filter on in the UI)
    """
    df = df.copy()

    if "Amount" not in df.columns or df.empty:
        df["is_anomaly"] = False
        df["anomaly_score"] = 0.0
        return df

    try:
        features = _engineer_features(df)
        scaler = StandardScaler()
        X = scaler.fit_transform(features.values)

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        preds = model.fit_predict(X)
        raw_scores = model.decision_function(X)  # higher = more normal

        df["is_anomaly"] = preds == -1

        # Rescale so higher = more suspicious, bounded to a friendly 0-100 range.
        inverted = -raw_scores
        lo, hi = inverted.min(), inverted.max()
        if hi - lo > 1e-9:
            df["anomaly_score"] = ((inverted - lo) / (hi - lo) * 100).round(2)
        else:
            df["anomaly_score"] = 0.0

    except Exception as e:
        print(f"Error in anomaly detection: {e}")
        df["is_anomaly"] = False
        df["anomaly_score"] = 0.0

    return df
