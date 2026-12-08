"""Final models: train each model once per subset, give it a 90% interval, score NASA's official
test set once, save it to models/.

python -m engine_rul.final [--subsets FD001 FD002] [--models xgboost lstm]

Training engines are split 80/20 by engine: 80% fit the model, 20% calibrate the interval (split
conformal) on test-like cut points. The test set chooses nothing; it is only scored.
"""

import argparse
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from engine_rul import ROOT, SEED
from engine_rul.conditions import N_CONDITIONS, Normaliser
from engine_rul.conformal import coverage, margin
from engine_rul.data import RUL_CAP, SUBSETS, add_rul, load
from engine_rul.evaluate import mae, nasa_score, rmse
from engine_rul.features import WINDOW, window_features
from engine_rul.models import MAX_TEST_RUL, MODELS, feature_columns, test_like_rows

CAL_SHARE = 0.2


def evaluate_subset(subset: str, train: pd.DataFrame, test: pd.DataFrame, true_rul,
                    model_names: list[str]) -> list[dict]:
    """train has rul/rul_raw (add_rul). true_rul: one value per test engine, in unit order."""
    split = GroupShuffleSplit(1, test_size=CAL_SHARE, random_state=SEED)
    fit_idx, cal_idx = next(split.split(train, groups=train["unit"]))
    fit_df, cal_df = train.iloc[fit_idx], train.iloc[cal_idx]
    norm = Normaliser(N_CONDITIONS[subset]).fit(fit_df)  # fit engines only, as in CV
    X_fit, X_cal, X_test = (window_features(norm.transform(d), norm.sensors)
                            for d in (fit_df, cal_df, test))
    cut = X_cal.index.get_indexer(test_like_rows(X_cal, MAX_TEST_RUL[subset]).index)
    last = X_test.groupby("unit").tail(1).index  # sorted by unit, like true_rul
    true_rul = np.asarray(true_rul, dtype=float)

    rows = []
    for name in model_names:
        cols = feature_columns(name, X_fit)
        model = MODELS[name]().fit(X_fit[cols], X_fit["rul"])
        cal_pred = np.clip(model.predict(X_cal[cols]), 0, None)[cut]
        m = margin(np.abs(cal_pred - X_cal["rul_raw"].to_numpy()[cut]))
        pred = np.clip(model.predict(X_test[cols]), 0, None)[last]
        rows.append({
            "subset": subset, "model": name,
            "test_rmse": rmse(true_rul, pred), "test_mae": mae(true_rul, pred),
            "test_nasa": nasa_score(true_rul, pred),  # sum over test engines, as published
            "coverage": coverage(true_rul, pred - m, pred + m), "width": 2 * m,
            "cal_margin": m,
            "bundle": {"normaliser": norm, "model": model, "cols": cols, "margin": m},
        })
    return rows


_MODEL_KEY = b"L" + (5).to_bytes(8, "big") + b"Model"  # UBJSON key inside a pickled Booster


def load_bundle(path) -> dict:
    """joblib.load that also opens XGBoost models saved on another platform.

    XGBoost pickles its random-generator state as platform-specific text, so a model saved on
    Colab (Linux) fails on Windows with "input stream corrupted". On that error, load only the
    model part (trees and parameters, a portable format). The generator state matters for
    training more trees, not for predicting.
    """
    import xgboost.core as xc

    original = xc.Booster.__setstate__

    def portable(self, state):
        try:
            original(self, state)
        except xc.XGBoostError:
            raw = bytes(state["handle"])
            at = raw.find(_MODEL_KEY)
            if at < 0:
                raise
            xc.Booster.__init__(self)
            self.load_model(bytearray(raw[at + len(_MODEL_KEY):-1]))

    xc.Booster.__setstate__ = portable
    try:
        return joblib.load(path)
    finally:
        xc.Booster.__setstate__ = original


def predict_rows(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted RUL for every row of raw engine data (columns unit, cycle, pred), using a saved
    bundle. Each engine's prediction uses only its own earlier cycles."""
    norm = bundle["normaliser"]
    X = window_features(norm.transform(df), norm.sensors)
    pred = np.clip(bundle["model"].predict(X[bundle["cols"]]), 0, None)
    return X[["unit", "cycle"]].assign(pred=pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=list(SUBSETS))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("engine-rul-test")
    (ROOT / "models").mkdir(exist_ok=True)
    rows = []
    for subset in args.subsets:
        train, test, true_rul = load(subset)
        t0 = time.time()
        for r in evaluate_subset(subset, add_rul(train), test, true_rul, args.models):
            bundle = r.pop("bundle")
            joblib.dump(bundle, ROOT / "models" / f"{subset}_{r['model']}.joblib")
            with mlflow.start_run(run_name=f"{subset}-{r['model']}-final"):
                mlflow.log_params({"subset": subset, "model": r["model"], "rul_cap": RUL_CAP,
                                   "window": WINDOW, "cal_share": CAL_SHARE})
                mlflow.log_metrics({k: v for k, v in r.items() if k not in ("subset", "model")})
            rows.append(r)
            print(f"{subset} {r['model']:14s} test RMSE {r['test_rmse']:6.2f} | 90% interval "
                  f"±{r['cal_margin']:5.1f}, coverage {r['coverage']:.0%}", flush=True)
        print(f"{subset} done in {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / "test_scores.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
