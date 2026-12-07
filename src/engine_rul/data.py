"""Load a C-MAPSS subset and add the remaining-useful-life label."""

import numpy as np
import pandas as pd

from engine_rul import RAW

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = ["s1", "s2", "s3"]
SENSORS = [f"x{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]
RUL_CAP = 125  # early in life RUL cannot be read from the sensors; common convention


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def load(subset: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(train, test, true RUL at each test engine's last cycle)."""
    train = _read(RAW / f"train_{subset}.txt")
    test = _read(RAW / f"test_{subset}.txt")
    true_rul = np.loadtxt(RAW / f"RUL_{subset}.txt")
    return train, test, true_rul


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """rul: capped training target. rul_raw: true cycles left, for test-like scoring."""
    raw = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df.assign(rul=raw.clip(upper=cap), rul_raw=raw)
