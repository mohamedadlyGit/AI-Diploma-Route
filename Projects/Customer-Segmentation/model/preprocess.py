"""Build the same five customer features for training and prediction."""

import numpy as np
import pandas as pd


FEATURES = ["Quantity", "Returns", "UnitPrice", "Description", "Country"]


def customer_profiles(transactions):
    """Summarize cleaned invoice lines into one record per customer."""
    return transactions.groupby("CustomerID").agg(
        Quantity=("Quantity", "sum"),
        Returns=("Returns", "sum"),
        UnitPrice=("UnitPrice", "mean"),
        Description=("Description", " ".join),
        Country=("Country", lambda countries: countries.mode().iloc[0]),
    )


def preprocess(data):
    """Accept customer profiles or raw invoice lines with signed quantities."""
    if isinstance(data, dict):
        data = pd.DataFrame([data])

    profiles = "Returns" in data
    required = FEATURES if profiles else ["CustomerID", "Quantity", "UnitPrice", "Description", "Country"]
    missing = [column for column in required if column not in data]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    if profiles:
        if "CustomerID" in data:
            data = data.set_index("CustomerID", verify_integrity=True)
        customers = data[FEATURES].copy()
    else:
        valid = (
            data["CustomerID"].notna()
            & data["Description"].notna()
            & data["Quantity"].abs().le(60000)
            & data["UnitPrice"].gt(0)
        )
        lines = data.loc[valid, required].copy()
        lines["Returns"] = lines["Quantity"].clip(upper=0).abs()
        lines["Quantity"] = lines["Quantity"].clip(lower=0)
        lines["Country"] = lines["Country"].fillna("Unknown")
        customers = customer_profiles(lines)

    if customers.empty:
        raise ValueError("No customers to segment after preprocessing.")
    numeric = customers[["Quantity", "Returns", "UnitPrice"]]
    if customers.isna().any().any() or not np.isfinite(numeric).all().all():
        raise ValueError("Provide all five features with finite numeric values.")
    if (numeric < 0).any().any() or customers["UnitPrice"].eq(0).any():
        raise ValueError("Totals must be non-negative and UnitPrice must be positive.")
    return customers
