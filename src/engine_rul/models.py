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
from engine_rul.lstm import LSTMRegressor

N_FOLDS = 5
CUTS_PER_ENGINE = 10
MIN_CUT = 20  # shortest official test engines have 19 to 31 cycles
# Largest true remaining life in each official test set (RUL_FDxxx.txt). Cuts with more life
# left than this never occur in the test set, and no capped model can predict them.
MAX_TEST_RUL = {"FD001": 145, "FD002": 194, "FD003": 145, "FD004": 195}

# ponytail: fixed, sensible hyperparameters; tune by CV only if a model is close to the best.
MODELS: dict[str, Callable[[], object]] = {
    "mean": DummyRegressor,
    "linear": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "random_forest": lambda: RandomForestRegressor(
        # max_samples and n_jobs=2 keep memory and time low enough for an 8 GB laptop
        n_estimators=200, min_samples_leaf=5, max_features=0.33, max_samples=0.5, n_jobs=2,
        random_state=SEED),
    "xgboost": lambda: XGBRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
        n_jobs=-1, random_state=SEED),
    "lstm": LSTMRegressor,  # needs torch (Colab); reads `unit` to build per-engine sequences
}


def feature_columns(model_name: str, feats: pd.DataFrame) -> list[str]:
    cols = [c for c in feats.columns if c not in ("unit", "rul", "rul_raw")]
    current = [c for c in cols if c.startswith("x") and "_" not in c]
    if model_name == "linear":  # baseline: current sensor values only, no history
        return current
    if model_name == "lstm":  # builds its own history from the raw sequence of each engine
        return ["unit", *current]
    return cols


def folds(train: pd.DataFrame, n_folds: int = N_FOLDS):
    """(fit_rows, val_rows) index pairs; every engine sits entirely on one side."""
    return GroupKFold(n_folds).split(train, groups=train["unit"])


def test_like_rows(feats: pd.DataFrame, max_rul: int,
                   per_engine: int = CUTS_PER_ENGINE) -> pd.DataFrame:
    """Mimic the official test set: engines cut off at random points, from MIN_CUT cycles on,
    with at most max_rul true cycles left (the range the test set covers)."""
    keep = (feats["cycle"] >= MIN_CUT) & (feats["rul_raw"] <= max_rul)
    eligible = feats[keep].sample(frac=1, random_state=SEED)
    return eligible.groupby("unit").head(per_engine)


def cross_validate(subset: str, model_name: str, train: pd.DataFrame) -> dict[str, float]:
    """train must already have `rul` (add_rul). Normaliser and features are re-fit per fold.

    rmse/mae/nasa: every cycle of the validation engines vs the capped target (flattering: the
    many early cycles at the cap are easy). cut_*: random cut points vs the true, uncapped
    remaining life, like the official test set. Use cut_rmse to compare with published results.
    """
    scores: dict[str, list[float]] = {"rmse": [], "mae": [], "nasa": [], "cut_rmse": [],
                                      "cut_nasa": []}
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
        cut = test_like_rows(X_val, MAX_TEST_RUL[subset])
        cut_pred = pred[X_val.index.get_indexer(cut.index)]  # rows keep their engine history
        scores["cut_rmse"].append(rmse(cut["rul_raw"], cut_pred))
        # per cut point, so it reads like the test-set score divided by its number of engines
        scores["cut_nasa"].append(nasa_score(cut["rul_raw"], cut_pred) / len(cut))
    return {f"cv_{k}_{stat}": float(f(v)) for k, v in scores.items()
            for stat, f in (("mean", np.mean), ("std", np.std))}
