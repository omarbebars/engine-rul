"""Failure analysis and README plots, from the saved Week 2 models (no training).

python -m engine_rul.report
"""

import numpy as np
import pandas as pd

BUCKETS = [0, 50, 100, 150, np.inf]
BUCKET_LABELS = ["0-50", "50-100", "100-150", "150+"]


def by_true_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Error and interval coverage per true-RUL bucket. df: true, pred, lower, upper."""
    err = df["pred"] - df["true"]
    inside = (df["true"] >= df["lower"]) & (df["true"] <= df["upper"])
    bucket = pd.cut(df["true"], BUCKETS, right=False, labels=BUCKET_LABELS)
    g = pd.DataFrame({"bucket": bucket, "err": err, "inside": inside}).groupby(
        "bucket", observed=True)
    return pd.DataFrame({
        "engines": g.size(),
        "rmse": g["err"].apply(lambda e: float(np.sqrt((e ** 2).mean()))),
        "mean_error": g["err"].mean(),  # above 0: predicts too much life left (the risky side)
        "coverage": g["inside"].mean(),
    }).reset_index()
