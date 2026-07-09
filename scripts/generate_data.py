"""
generate_data.py
-----------------
One-off utility script used to build the sample dataset shipped with this
project (../data/transactions.csv).

The original sample file only had 20 rows, which is too small to
meaningfully demonstrate an unsupervised anomaly-detection model. This
script generates a larger, reproducible, synthetic dataset that:

  1. Simulates ~30 days of "normal" card-present purchase behaviour for a
     small set of cardholders across a handful of US cities.
  2. Injects a small number (~5%) of clearly anomalous transactions
     (unusually large amounts, odd hours, geographically inconsistent
     locations) to represent fraud.
  3. Stores a hidden ground-truth label (`is_fraud`) so that, in the
     accompanying notebook, the unsupervised IsolationForest model's
     predictions can be scored against a known answer (precision/recall/
     F1) -- something a real fraud team could never do with unlabeled
     production data, but is valuable for demonstrating model quality in
     an academic setting.

Re-run with `python generate_data.py` to regenerate ../data/transactions.csv.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_NORMAL = 190
N_FRAUD = 10
START_DATE = pd.Timestamp("2024-03-01")
N_DAYS = 30

LOCATIONS = [
    "New York", "Los Angeles", "Chicago", "Boston", "San Francisco",
    "Seattle", "Miami", "Dallas", "Atlanta", "Denver",
]

MERCHANTS_BY_CATEGORY = {
    "Grocery": ["FreshMart", "WholeFoods Co", "CityGrocer", "GreenBasket"],
    "Restaurant": ["BistroNo5", "PastaPlace", "BurgerHub", "SushiSpot"],
    "Electronics": ["TechWorld", "GadgetZone", "ByteShop"],
    "Travel": ["SkyAir", "CityCabs", "RailLine"],
    "Retail": ["StyleStore", "UrbanWear", "ShoeBox"],
    "Online": ["WebCart", "QuickBuy", "ClickShop"],
}

CATEGORY_AMOUNT_RANGE = {
    "Grocery": (15, 150),
    "Restaurant": (10, 120),
    "Electronics": (50, 900),
    "Travel": (40, 600),
    "Retail": (20, 300),
    "Online": (10, 250),
}


def _random_timestamp(rng, day_offset):
    """A plausible shopping-hour timestamp (7am - 11pm) on a given day."""
    hour = rng.integers(7, 23)
    minute = rng.integers(0, 60)
    return START_DATE + pd.Timedelta(days=day_offset, hours=int(hour), minutes=int(minute))


def generate_normal_transactions(rng, n):
    rows = []
    categories = list(CATEGORY_AMOUNT_RANGE.keys())
    for i in range(n):
        day_offset = rng.integers(0, N_DAYS)
        category = rng.choice(categories)
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        low, high = CATEGORY_AMOUNT_RANGE[category]
        amount = round(rng.uniform(low, high), 2)
        location = rng.choice(LOCATIONS)
        ts = _random_timestamp(rng, day_offset)
        rows.append({
            "Amount": amount,
            "Time": ts,
            "Location": location,
            "Merchant": merchant,
            "Category": category,
            "is_fraud": 0,
        })
    return rows


def generate_fraud_transactions(rng, n):
    """A mix of three classic fraud patterns seen in real card data."""
    rows = []
    categories = list(CATEGORY_AMOUNT_RANGE.keys())
    for i in range(n):
        pattern = rng.choice(["huge_amount", "odd_hour", "location_jump"])
        day_offset = rng.integers(0, N_DAYS)
        category = rng.choice(categories)
        merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
        location = rng.choice(LOCATIONS)

        if pattern == "huge_amount":
            amount = round(rng.uniform(1800, 5000), 2)
            ts = _random_timestamp(rng, day_offset)
        elif pattern == "odd_hour":
            amount = round(rng.uniform(200, 1200), 2)
            hour = rng.choice([1, 2, 3, 4])
            ts = START_DATE + pd.Timedelta(days=int(day_offset), hours=int(hour),
                                            minutes=int(rng.integers(0, 60)))
        else:  # location_jump: large purchase far from the cardholder's usual cities
            amount = round(rng.uniform(500, 2500), 2)
            location = rng.choice(["Lagos", "Manila", "Kyiv", "Bucharest"])
            ts = _random_timestamp(rng, day_offset)

        rows.append({
            "Amount": amount,
            "Time": ts,
            "Location": location,
            "Merchant": merchant,
            "Category": category,
            "is_fraud": 1,
        })
    return rows


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    rows = generate_normal_transactions(rng, N_NORMAL) + generate_fraud_transactions(rng, N_FRAUD)
    df = pd.DataFrame(rows)
    df = df.sort_values("Time").reset_index(drop=True)
    df.insert(0, "TransactionID", range(1, len(df) + 1))
    df["Time"] = df["Time"].dt.strftime("%Y-%m-%d %H:%M")

    out_path = "../data/transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows ({df['is_fraud'].sum()} fraud) to {out_path}")


if __name__ == "__main__":
    main()
