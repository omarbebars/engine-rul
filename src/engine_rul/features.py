"""Window features: what each sensor looks like over an engine's last WINDOW cycles.

Only past and current cycles are used (rolling windows look back), so a feature at cycle t is
the same whether or not later cycles exist. That matters because test engines are cut off.
"""

import numpy as np
import pandas as pd

from engine_rul.conditions import Normaliser

WINDOW = 30


def window_features(df: pd.DataFrame, sensors: list[str], window: int = WINDOW) -> pd.DataFrame:
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    c = df["cycle"].astype(float)
    raw = {"c": c, "c2": c * c}
    for s in sensors:
        raw[s], raw[f"{s}2"], raw[f"{s}c"] = df[s], df[s] ** 2, df[s] * c
    # Rolling means of x, x^2, x*c, c, c^2 give mean, std and least-squares slope in one pass.
    m = (pd.DataFrame(raw).groupby(df["unit"]).rolling(window, min_periods=1).mean()
         .reset_index(level=0, drop=True).sort_index())
    var_c = m["c2"] - m["c"] ** 2
    out = df[[col for col in ("unit", "cycle", "rul", "rul_raw") if col in df]].copy()
    for s in sensors:
        out[s] = df[s]
        out[f"{s}_mean"] = m[s]
        out[f"{s}_std"] = np.sqrt((m[f"{s}2"] - m[s] ** 2).clip(lower=0))
        slope = (m[f"{s}c"] - m[s] * m["c"]) / var_c.where(var_c > 1e-9)
        out[f"{s}_slope"] = slope.fillna(0.0)  # one cycle so far: no trend yet
    return out


def last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    last = df.sort_values("cycle").groupby("unit").tail(1)
    return last.sort_values("unit").reset_index(drop=True)


def prepare(fit_df: pd.DataFrame, apply_df: pd.DataFrame, n_conditions: int,
            window: int = WINDOW) -> pd.DataFrame:
    """Fit the normaliser on fit_df only, apply it to apply_df, build window features."""
    norm = Normaliser(n_conditions).fit(fit_df)
    return window_features(norm.transform(apply_df), norm.sensors, window)
