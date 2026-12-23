"""Existing forecasting algorithms used as comparators for ST-AFC.

All ML models follow the RatioModel convention from `monthly.py`: they predict
y / y_same_period_last_year from the same feature matrix, so they can follow
level changes. `seq` models also read the last L observations (lag_1..lag_L).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anfis import ANFIS
from .monthly import RatioModel, ml_matrix
from .pso import pso_anfis


# --------------------------------------------------------------- ANFIS family
class ANFISRegressor:
    """Standard first-order ANFIS (hybrid learning), early stopping on the last 15 %."""

    def __init__(self, n_rules=5, pso=False, epochs=200, seed=0):
        self.n_rules, self.pso, self.epochs, self.seed = n_rules, pso, epochs, seed

    def fit(self, X, y):
        nv = max(6, len(X) // 7)
        self.m = ANFIS(n_rules=self.n_rules, order=1, epochs=self.epochs, lr=0.01,
                       patience=25, ridge=1e-3, random_state=self.seed)
        if self.pso:
            pso_anfis(self.m, X[:-nv], y[:-nv], X[-nv:], y[-nv:], n_particles=15, iters=20, seed=self.seed)
            self.m.fit(X[:-nv], y[:-nv], X[-nv:], y[-nv:], init=False)
        else:
            self.m.fit(X[:-nv], y[:-nv], X[-nv:], y[-nv:])
        self.m.fit_consequents(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def anfis_model():
    return RatioModel("ANFIS", ANFISRegressor())


def pso_anfis_model():
    return RatioModel("PSO-ANFIS", ANFISRegressor(pso=True))


def lightgbm_model():
    import lightgbm as lgb

    return RatioModel("LightGBM", lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=5,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=0, verbose=-1))


# --------------------------------------------------------------- Holt-Winters
class HoltWinters:
    """Additive damped-trend Holt-Winters, refit on the full history at every origin."""

    name = "Holt-Winters (ETS)"

    def __init__(self, series: np.ndarray, season: int, h: int):
        self.y, self.L, self.h = np.asarray(series, float), season, h

    def fit(self, S):
        return self

    def predict(self, S):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        out = []
        for t in S["pos"].to_numpy():
            hist = self.y[: t + 1]
            m = ExponentialSmoothing(hist, trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=self.L, initialization_method="estimated").fit()
            out.append(m.forecast(self.h)[-1])
        return np.array(out)


# --------------------------------------------------------------- NumPy LSTM
def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTM:
    """Single-layer LSTM over a scalar sequence; last hidden state + static features -> linear head.

    Trained full-batch with Adam and back-propagation through time. `warm_start`
    keeps the weights between fits (standard for periodically updated networks).
    """

    def __init__(self, hidden=12, epochs=250, warm_epochs=40, lr=0.01, l2=1e-4, seed=0, warm_start=True):
        self.H, self.epochs, self.warm_epochs, self.lr, self.l2 = hidden, epochs, warm_epochs, lr, l2
        self.seed, self.warm_start, self.p = seed, warm_start, None

    def _init(self, F):
        rng = np.random.default_rng(self.seed)
        H = self.H
        self.p = {
            "Wx": rng.normal(0, 0.3, (1, 4 * H)), "Wh": rng.normal(0, 0.3 / np.sqrt(H), (H, 4 * H)),
            "b": np.r_[np.zeros(H), np.ones(H), np.zeros(2 * H)],  # forget-gate bias 1
            "Wo": rng.normal(0, 0.1, (H + F, 1)), "bo": np.zeros(1),
        }

    def _forward(self, seq, stat):
        N, T = seq.shape
        H, p = self.H, self.p
        h, c = np.zeros((N, H)), np.zeros((N, H))
        cache = []
        for t in range(T):
            z = seq[:, t : t + 1] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i, f, o, g = _sig(z[:, :H]), _sig(z[:, H:2 * H]), _sig(z[:, 2 * H:3 * H]), np.tanh(z[:, 3 * H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            cache.append((h, c, i, f, o, g, c_new))
            h, c = h_new, c_new
        feat = np.hstack([h, stat])
        return (feat @ p["Wo"] + p["bo"]).ravel(), feat, cache

    def loss_and_grads(self, seq, stat, y):
        p, H = self.p, self.H
        yhat, feat, cache = self._forward(seq, stat)
        N, T = seq.shape
        err = yhat - y
        loss = np.mean(err**2) + self.l2 * sum(np.sum(p[k] ** 2) for k in ("Wx", "Wh", "Wo"))
        dy = (2 / N) * err[:, None]
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = feat.T @ dy + 2 * self.l2 * p["Wo"]
        g["bo"] = dy.sum(0)
        dh = (dy @ p["Wo"].T)[:, :H]
        dc = np.zeros((N, H))
        for t in reversed(range(T)):
            h_prev, c_prev, i, f, o, gg, c_new = cache[t]
            tc = np.tanh(c_new)
            do = dh * tc
            dc = dc + dh * o * (1 - tc**2)
            di, df, dg = dc * gg, dc * c_prev, dc * i
            dz = np.hstack([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - gg**2)])
            g["Wx"] += seq[:, t : t + 1].T @ dz
            g["Wh"] += h_prev.T @ dz
            g["b"] += dz.sum(0)
            dh = dz @ p["Wh"].T
            dc = dc * f
        g["Wx"] += 2 * self.l2 * p["Wx"]
        g["Wh"] += 2 * self.l2 * p["Wh"]
        return loss, g

    def fit(self, seq, stat, y):
        warm = self.warm_start and self.p is not None
        if not warm:
            self._init(stat.shape[1])
        epochs = self.warm_epochs if warm else self.epochs
        nv = max(6, len(y) // 7)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, wait = np.inf, None, 0
        for ep in range(1, epochs + 1):
            _, g = self.loss_and_grads(seq[:-nv], stat[:-nv], y[:-nv])
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                self.p[k] -= self.lr * (m[k] / (1 - 0.9**ep)) / (np.sqrt(v[k] / (1 - 0.999**ep)) + 1e-8)
            val = np.mean((self._forward(seq[-nv:], stat[-nv:])[0] - y[-nv:]) ** 2)
            if val < best - 1e-9:
                best, best_p, wait = val, {k: x.copy() for k, x in self.p.items()}, 0
            else:
                wait += 1
                if wait >= 30:
                    break
        self.p = best_p
        return self

    def predict(self, seq, stat):
        return self._forward(seq, stat)[0]


class LSTMModel:
    """LSTM over the last L loads (scaled by their mean) + the static ML features; ratio target."""

    name = "LSTM (NumPy)"

    def __init__(self, L: int, **kw):
        self.L, self.net = L, NumpyLSTM(**kw)

    def _seq(self, S):
        lags = S[[f"lag_{k}" for k in range(self.L, 0, -1)]].to_numpy()  # oldest -> newest
        return lags / lags.mean(axis=1, keepdims=True) - 1

    def fit(self, S):
        X = ml_matrix(S)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        r = S["y"].to_numpy() / S["y_same_month_ly"].to_numpy()
        self.rm = r.mean()
        self.net.fit(self._seq(S) * 10, (X - self.mu) / self.sd, (r - self.rm) * 10)
        return self

    def predict(self, S):
        X = (ml_matrix(S) - self.mu) / self.sd
        r = self.net.predict(self._seq(S) * 10, X) / 10 + self.rm
        return r * S["y_same_month_ly"].to_numpy()


# ------------------------------------------------- non-fuzzy adaptive corrections
class BiasCorrection:
    """Adaptive bias only: correction = c0 (equivalent to ST-AFC's baseline rule alone)."""

    name = "bias correction"

    def __init__(self, penalty=1e-6):
        self.penalty = penalty

    def define_terms(self, Z):
        self.c0 = 0.0
        return self

    def update(self, Z, r, pos=None):
        self.c0 = float(np.sum(r) / (len(r) + self.penalty))
        return self

    def correction(self, Z):
        return np.full(len(Z), self.c0)


class LinearCorrection:
    """Adaptive linear correction on the same 3 inputs as ST-AFC (no rules)."""

    name = "linear correction"

    def __init__(self, penalty=1.0):
        self.penalty = penalty

    def define_terms(self, Z):
        Z = np.asarray(Z, float)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        self.a = np.zeros(Z.shape[1] + 1)
        return self

    def update(self, Z, r, pos=None):
        A = np.c_[np.ones(len(Z)), (np.asarray(Z, float) - self.mu) / self.sd]
        pen = np.r_[1e-6, np.full(A.shape[1] - 1, self.penalty)]
        self.a = np.linalg.solve(A.T @ A + np.diag(pen), A.T @ np.asarray(r, float))
        return self

    def correction(self, Z):
        return np.c_[np.ones(len(Z)), (np.asarray(Z, float) - self.mu) / self.sd] @ self.a


def add_lags(S: pd.DataFrame, series: np.ndarray, L: int) -> pd.DataFrame:
    """lag_k = series[origin - k + 1] (lag_1 = value at the origin)."""
    S = S.copy()
    pos = S["pos"].to_numpy()
    for k in range(1, L + 1):
        S[f"lag_{k}"] = series[pos - k + 1]
    return S
