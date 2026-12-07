"""The classic model ladder and leakage-safe cross-validation (grouped by engine)."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from engine_rul import SEED
from engine_rul.conditions import N_CONDITIONS
from engine_rul.evaluate import mae, nasa_score, rmse
from engine_rul.features import prepare

N_FOLDS = 5

# ponytail: fixed, sensible hyperparameters; tune by CV only if a model is close to the best.
MODELS: dict[str, Callable[[], object]] = {
    "mean": DummyRegressor,
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=SEED),
    "xgboost": lambda: XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
        n_jobs=-1, random_state=SEED),
}


def feature_columns(model_name: str, feats: pd.DataFrame) -> list[str]:
    cols = [c for c in feats.columns if c not in ("unit", "rul")]
    if model_name == "linear":  # baseline: current sensor values only, no history
        return [c for c in cols if c.startswith("x") and "_" not in c]
    return cols


def folds(train: pd.DataFrame, n_folds: int = N_FOLDS):
    """(fit_rows, val_rows) index pairs; every engine sits entirely on one side."""
    return GroupKFold(n_folds).split(train, groups=train["unit"])


def cross_validate(subset: str, model_name: str, train: pd.DataFrame) -> dict[str, float]:
    """train must already have `rul`. Normaliser and features are re-fit inside every fold."""
    scores: dict[str, list[float]] = {"rmse": [], "mae": [], "nasa": []}
    for fit_idx, val_idx in folds(train):
        fit_df, val_df = train.iloc[fit_idx], train.iloc[val_idx]
        X_fit = prepare(fit_df, fit_df, N_CONDITIONS[subset])
        X_val = prepare(fit_df, val_df, N_CONDITIONS[subset])
        cols = feature_columns(model_name, X_fit)
        model = MODELS[model_name]().fit(X_fit[cols], X_fit["rul"])
        pred = np.clip(model.predict(X_val[cols]), 0, None)
        scores["rmse"].append(rmse(X_val["rul"], pred))
        scores["mae"].append(mae(X_val["rul"], pred))
        # NASA score is a sum, so normalise per engine to compare folds of different sizes
        scores["nasa"].append(nasa_score(X_val["rul"], pred) / X_val["unit"].nunique())
    return {f"cv_{k}_{stat}": float(f(v)) for k, v in scores.items()
            for stat, f in (("mean", np.mean), ("std", np.std))}
