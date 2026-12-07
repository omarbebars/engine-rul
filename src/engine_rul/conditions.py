"""Per-operating-condition sensor standardisation, fitted on training rows only.

FD002/FD004 mix six flight conditions; raw sensor levels jump between them and hide the slow
wear signal. Cluster the three operational settings, then standardise each sensor within its
condition.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from engine_rul import SEED
from engine_rul.data import SENSORS, SETTINGS

N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


class Normaliser:
    def __init__(self, n_conditions: int):
        self.n_conditions = n_conditions

    def _condition(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[SETTINGS].to_numpy())

    def fit(self, df: pd.DataFrame) -> "Normaliser":
        if self.n_conditions > 1:
            self.kmeans = KMeans(self.n_conditions, n_init=10, random_state=SEED)
            self.kmeans.fit(df[SETTINGS].to_numpy())
        grouped = df[SENSORS].groupby(self._condition(df))
        self.mean, self.std = grouped.mean(), grouped.std(ddof=0)
        # A sensor is useful only if it varies within at least one condition.
        self.sensors = [s for s in SENSORS if (self.std[s] > 1e-6).any()]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cond = self._condition(df)
        mean = self.mean.loc[cond, self.sensors].to_numpy()
        std = self.std.loc[cond, self.sensors].replace(0, 1).to_numpy()
        out = df.drop(columns=SENSORS).copy()
        out[self.sensors] = (df[self.sensors].to_numpy() - mean) / std
        out["condition"] = cond
        return out
