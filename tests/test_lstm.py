"""LSTM sequences: built from each engine's own past rows only. Fit test needs torch (Colab)."""

import numpy as np
import pandas as pd
import pytest
from test_pipeline import engine

from engine_rul.data import add_rul
from engine_rul.features import window_features
from engine_rul.lstm import LSTMRegressor, sequences
from engine_rul.models import feature_columns


def test_sequences_pad_short_engines_and_never_mix_units():
    X = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "a": [1.0, 2.0, 3.0, 10.0, 20.0]})
    s = sequences(X, window=4)
    assert s.shape == (5, 4, 1)
    assert s[2, :, 0].tolist() == [1.0, 1.0, 2.0, 3.0]  # padded with first row, ends at row
    assert s[3, :, 0].tolist() == [10.0, 10.0, 10.0, 10.0]  # unit 2 never sees unit 1


def test_sequences_reject_unsorted_units():
    X = pd.DataFrame({"unit": [1, 2, 1], "a": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        sequences(X, window=2)


def test_lstm_fits_and_predicts_one_value_per_row():
    pytest.importorskip("torch")
    df = add_rul(pd.concat([engine(u, 40 + 5 * u) for u in range(1, 7)]))
    X = window_features(df, ["x1", "x2", "x3"])
    cols = feature_columns("lstm", X)
    assert cols[0] == "unit" and "x1" in cols and "x1_mean" not in cols
    pred = LSTMRegressor(epochs=2).fit(X[cols], X["rul"]).predict(X[cols])
    assert pred.shape == (len(X),) and np.isfinite(pred).all()
