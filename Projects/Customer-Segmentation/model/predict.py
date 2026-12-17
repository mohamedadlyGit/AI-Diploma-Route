"""Predict customer segments using the notebook's exported model."""

from pathlib import Path

import joblib

if __package__:
    from .preprocess import preprocess
else:
    from preprocess import preprocess


MODEL_PATH = Path(__file__).with_name("customer_segmentation.joblib")


def inference(data):
    """Return each customer's five features, cluster ID and segment name."""
    customers = preprocess(data)
    saved = joblib.load(MODEL_PATH)
    customers["Cluster"] = saved["pipeline"].predict(customers)
    customers["Segment"] = customers["Cluster"].map(saved["segment_names"])
    return customers


if __name__ == "__main__":
    example = {
        "Quantity": 900,
        "Returns": 15,
        "UnitPrice": 2.55,
        "Description": "WHITE HANGING HEART T-LIGHT HOLDER",
        "Country": "United Kingdom",
    }
    print(inference(example).to_string(index=False))
