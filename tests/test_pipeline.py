"""Offline tests on small synthetic engines: labels, no leakage, features, metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from engine_rul.conditions import Normaliser
from engine_rul.conformal import coverage, margin
from engine_rul.data import SENSORS, SETTINGS, add_rul
from engine_rul.evaluate import nasa_score
from engine_rul.features import last_cycle, window_features
from engine_rul.final import evaluate_subset, load_bundle, predict_rows
from engine_rul.models import folds
from engine_rul.models import test_like_rows as cut_rows
from engine_rul.report import by_true_rul


def engine(unit: int, n: int, offset: float = 0.0, conditions: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(unit)
    cyc = np.arange(1, n + 1)
    df = pd.DataFrame({"unit": unit, "cycle": cyc})
    cond = cyc % conditions
    for i, s in enumerate(SETTINGS):
        df[s] = cond * 10.0 * (i + 1)
    for i, s in enumerate(SENSORS):
        df[s] = offset + cond * 100 + 0.01 * i * cyc + rng.normal(0, 1, n)
    df["x5"] = 7.0  # constant sensor, should be dropped
    return df


def test_add_rul_caps_and_counts_down():
    df = add_rul(engine(1, 130))
    assert df["rul"].iloc[0] == 125 and df["rul"].iloc[-6] == 5 and df["rul"].iloc[-1] == 0
    assert df["rul_raw"].iloc[0] == 129  # uncapped truth, used for test-like scoring


def test_normaliser_fits_only_on_fit_frame_and_drops_constant_sensor():
    fit = pd.concat([engine(1, 50), engine(2, 50)])
    other = engine(3, 50, offset=1000.0)
    norm = Normaliser(1).fit(fit)
    assert "x5" not in norm.sensors
    assert norm.mean.loc[0, "x1"] == pytest.approx(fit["x1"].mean())
    # Applying to a shifted engine shows the shift instead of hiding it.
    assert norm.transform(other)["x1"].mean() > 100


def test_conditions_are_removed_and_transform_ignores_row_order():
    fit = pd.concat([engine(u, 60, conditions=3) for u in (1, 2, 3)], ignore_index=True)
    norm = Normaliser(3).fit(fit)
    t = norm.transform(fit)
    assert t.groupby("condition")["x1"].mean().abs().max() < 1e-9
    shuffled = norm.transform(fit.sample(frac=1, random_state=0)).sort_index()
    pd.testing.assert_frame_equal(shuffled, t.sort_index())


def test_window_features_slope_short_engine_and_no_lookahead():
    df = engine(1, 3)[["unit", "cycle"]].assign(x1=[1.0, 3.0, 5.0])
    f = window_features(df, ["x1"])
    assert not f.isna().any().any()  # 3-cycle engine: still features, no NaN
    assert f["x1_slope"].tolist() == pytest.approx([0.0, 2.0, 2.0])

    full = engine(1, 80)
    sensors = [s for s in SENSORS if s != "x5"]
    later = window_features(full, sensors)
    cut = window_features(full[full.cycle <= 40], sensors)
    pd.testing.assert_frame_equal(later.iloc[:40], cut)


def test_last_cycle_one_row_per_engine():
    df = pd.concat([engine(2, 5), engine(1, 9)])
    assert last_cycle(df)[["unit", "cycle"]].values.tolist() == [[1, 9], [2, 5]]


def test_folds_never_share_engines():
    train = pd.concat([engine(u, 20) for u in range(1, 21)])
    for fit_idx, val_idx in folds(train):
        assert not set(train.iloc[fit_idx]["unit"]) & set(train.iloc[val_idx]["unit"])


def test_nasa_score_penalises_late_more_than_early():
    late, early = nasa_score([0], [10]), nasa_score([10], [0])
    assert late == pytest.approx(math.e - 1)
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late > early


def test_cut_rows_mimic_test_set():
    feats = add_rul(pd.concat([engine(1, 100), engine(2, 15)]))  # engine 2 too short to cut
    cut = cut_rows(feats, max_rul=50)
    assert cut["cycle"].min() >= 20 and set(cut["unit"]) == {1} and len(cut) == 10
    assert cut["rul_raw"].max() <= 50  # no cut with more life left than the test set has


def test_conformal_margin_covers_about_90_percent():
    # The guarantee is on average over calibration sets: between 90% and 90% + 1/(n+1).
    rng = np.random.default_rng(0)
    new = rng.normal(0, 10, 5000)
    covs = [coverage(new, -m, m) for m in (margin(np.abs(rng.normal(0, 10, 99)))
                                           for _ in range(300))]
    assert 0.89 <= np.mean(covs) <= 0.92


def test_conformal_margin_small_calibration_set():
    assert margin([1, 2, 3, 4, 5, 6, 7, 8, 9]) == 9  # rank ceil(10 * 0.9) = 9
    assert margin([1, 2, 3]) == np.inf  # too few points for a 90% guarantee


def toy_final(models=("mean", "ridge")):
    train = add_rul(pd.concat([engine(u, 60 + 4 * u) for u in range(1, 11)]))
    full = [engine(u, 80) for u in range(1, 5)]
    test = pd.concat([e[e["cycle"] <= 30 + 10 * i] for i, e in enumerate(full)])
    true_rul = np.array([80 - (30 + 10 * i) for i in range(4)])
    return test, evaluate_subset("FD001", train, test, true_rul, list(models))


def test_final_scores_last_cycle_with_intervals():
    _, rows = toy_final()
    assert [r["model"] for r in rows] == ["mean", "ridge"]
    for r in rows:
        assert 0 <= r["coverage"] <= 1 and r["width"] == pytest.approx(2 * r["cal_margin"])
        assert r["test_rmse"] >= 0 and np.isfinite(r["cal_margin"]) and "bundle" in r


def test_predict_rows_one_engine_does_not_depend_on_others():
    test, rows = toy_final(["ridge"])
    bundle = rows[0]["bundle"]
    both = predict_rows(bundle, test)
    alone = predict_rows(bundle, test[test["unit"] == 1])
    assert len(both) == len(test) and (both["pred"] >= 0).all()
    assert np.allclose(both[both["unit"] == 1]["pred"], alone["pred"])


def test_by_true_rul_buckets():
    df = pd.DataFrame({"true": [10, 60, 160], "pred": [20, 60, 125],
                       "lower": [0, 50, 100], "upper": [40, 70, 150]})
    t = by_true_rul(df).set_index("bucket")
    assert t.loc["0-50", "mean_error"] == 10 and t.loc["150+", "coverage"] == 0
    assert t["engines"].sum() == 3


def test_load_bundle_reads_xgboost_saved_on_another_platform(tmp_path):
    # XGBoost pickles its random-generator state as platform-specific text: a model saved on
    # Colab (Linux) failed on Windows with "input stream corrupted". Simulate by breaking it.
    import pickle

    from xgboost import XGBRegressor

    X, y = np.random.default_rng(0).random((60, 3)), np.arange(60.0)
    model = XGBRegressor(n_estimators=5, random_state=42).fit(X, y)
    raw = pickle.dumps({"model": model})
    at = raw.find(b"rng_state") + 19  # first character of the saved generator state
    (tmp_path / "m.joblib").write_bytes(raw[:at] + b"z" + raw[at + 1:])
    loaded = load_bundle(tmp_path / "m.joblib")["model"]
    assert np.allclose(loaded.predict(X), model.predict(X))
