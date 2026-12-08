"""LSTM regressor: reads each engine's last WINDOW cycles of normalised sensor values.

Same fit/predict interface as the sklearn models, so cross-validation treats it alike. X holds
`unit` plus feature columns, rows sorted by unit then cycle (as window_features returns them).
torch is optional: it is preinstalled on Colab, where the LSTM trains (pip install -e .[lstm]).
"""

import copy

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from engine_rul import SEED
from engine_rul.data import RUL_CAP
from engine_rul.features import WINDOW

try:
    import torch
    from torch import nn
except ImportError:  # laptop without torch: sequences() and the other models still work
    torch = None


def sequences(X: pd.DataFrame, window: int = WINDOW) -> np.ndarray:
    """(rows, window, features): row i's sequence ends at row i and holds only earlier rows of
    the same engine. Engines shorter than the window are front-padded with their first row."""
    units = X["unit"].to_numpy()
    if (np.diff(units) < 0).any():
        raise ValueError("rows must be sorted by unit, then cycle")
    vals = X.drop(columns="unit").to_numpy(np.float32)
    out = np.empty((len(X), window, vals.shape[1]), np.float32)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(X)], strict=True):
        block = vals[s:e]
        padded = np.concatenate([np.repeat(block[:1], window - 1, axis=0), block])
        out[s:e] = sliding_window_view(padded, window, axis=0).transpose(0, 2, 1)
    return out


if torch is not None:

    class _Net(nn.Module):
        def __init__(self, n_in: int, hidden: int, layers: int):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True,
                                dropout=0.1 if layers > 1 else 0.0)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)


class LSTMRegressor:
    def __init__(self, window: int = WINDOW, hidden: int = 64, layers: int = 2, epochs: int = 40,
                 batch: int = 256, lr: float = 1e-3, patience: int = 5):
        self.window, self.hidden, self.layers = window, hidden, layers
        self.epochs, self.batch, self.lr, self.patience = epochs, batch, lr, patience

    def fit(self, X: pd.DataFrame, y) -> "LSTMRegressor":
        if torch is None:
            raise ImportError("The LSTM needs torch: pip install -e .[lstm] (Colab has it)")
        torch.manual_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        xs = torch.from_numpy(sequences(X, self.window)).to(device)
        ys = torch.from_numpy(np.asarray(y, np.float32) / RUL_CAP).to(device)
        # Early stopping on 10% of the fit engines (whole engines, so no leakage within).
        units = X["unit"].to_numpy()
        uniq = np.unique(units)
        held = np.random.default_rng(SEED).choice(uniq, max(1, len(uniq) // 10), replace=False)
        val = torch.from_numpy(np.flatnonzero(np.isin(units, held))).to(device)
        fit = torch.from_numpy(np.flatnonzero(~np.isin(units, held))).to(device)

        net = _Net(xs.shape[2], self.hidden, self.layers).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
        gen = torch.Generator(device=device).manual_seed(SEED)
        for _ in range(self.epochs):
            net.train()
            order = fit[torch.randperm(len(fit), generator=gen, device=device)]
            for i in range(0, len(order), self.batch):
                b = order[i:i + self.batch]
                loss = nn.functional.mse_loss(net(xs[b]), ys[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            val_loss = float(((self._run(net, xs[val]) - ys[val]) ** 2).mean())
            if val_loss < best:
                best, best_state, bad = val_loss, copy.deepcopy(net.state_dict()), 0
            elif (bad := bad + 1) >= self.patience:
                break
        net.load_state_dict(best_state)
        self.net = net.cpu()  # saved models load on machines without a GPU
        return self

    @staticmethod
    def _run(net, xs, chunk: int = 4096):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(xs[i:i + chunk]) for i in range(0, len(xs), chunk)])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        xs = torch.from_numpy(sequences(X, self.window))
        return self._run(self.net, xs).numpy() * RUL_CAP
