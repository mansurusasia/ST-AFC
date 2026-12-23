"""eTS: evolving Takagi-Sugeno model (Angelov & Filev, IEEE TSMC-B 34(1), 2004).

First-order TS rules with Gaussian membership exp(-(4/r^2)||x - x*||^2) on min-max scaled inputs.
Rule centres come from recursive potential-based clustering in the joint input-output space;
consequents are learned by locally (fuzzily) weighted recursive least squares.
Implemented from the published algorithm (no external package).
"""

from __future__ import annotations

import numpy as np


class ETS:
    def __init__(self, r: float = 0.3, omega: float = 1000.0):
        self.r, self.omega = r, omega
        self.alpha = 4.0 / r ** 2

    # ------------------------------------------------------------ scaling (fixed once)
    def set_scaling(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.xlo, self.xsp = X.min(0), np.maximum(X.max(0) - X.min(0), 1e-9)
        self.ylo, self.ysp = y.min(), max(y.max() - y.min(), 1e-9)
        self.k = 0
        self.centers = np.empty((0, X.shape[1] + 1))  # joint [x, y] scaled
        self.P = np.empty(0)
        self.theta = np.empty((0, X.shape[1] + 1))
        self.C = np.empty((0, X.shape[1] + 1, X.shape[1] + 1))
        self.potential_log = []
        return self

    def _sx(self, X):
        return (np.atleast_2d(X) - self.xlo) / self.xsp

    def _lam(self, xs, centers_x):
        d2 = ((xs[:, None, :] - centers_x[None]) ** 2).sum(-1)
        lw = -self.alpha * d2
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw)
        return w / w.sum(1, keepdims=True)

    # ------------------------------------------------------------ one streaming step
    def partial_fit_one(self, x, y):
        xs = self._sx(x)[0]
        ys = (y - self.ylo) / self.ysp
        z = np.r_[xs, ys]
        d = len(xs)
        xe = np.r_[1.0, xs]
        self.k += 1
        k = self.k
        if k == 1:
            self.centers, self.P = z[None].copy(), np.array([1.0])
            self.theta = np.zeros((1, d + 1))
            self.C = (self.omega * np.eye(d + 1))[None].copy()
            self.beta, self.sigma = z.copy(), float(z @ z)
            self.potential_log.append(1.0)
        else:
            th = float(z @ z)
            nu = float(z @ self.beta)
            Pz = (k - 1) / ((k - 1) * (th + 1) + self.sigma - 2 * nu)
            self.potential_log.append(Pz)
            d2c = ((self.centers - z) ** 2).sum(1)
            self.P = (k - 1) * self.P / (k - 2 + self.P + self.P * d2c)
            self.beta += z
            self.sigma += th
            if Pz > self.P.max():
                dist = np.sqrt(d2c)
                j = int(dist.argmin())
                if Pz / self.P.max() - dist[j] / self.r >= 1:
                    self.centers[j], self.P[j] = z, Pz
                else:
                    lam = self._lam(xs[None], self.centers[:, :d])[0]
                    self.centers = np.vstack([self.centers, z])
                    self.P = np.r_[self.P, Pz]
                    self.theta = np.vstack([self.theta, lam @ self.theta])
                    self.C = np.concatenate([self.C, (self.omega * np.eye(d + 1))[None]])
        # locally weighted RLS
        lam = self._lam(xs[None], self.centers[:, :d])[0]
        for i, l in enumerate(lam):
            Ci = self.C[i]
            Cx = Ci @ xe
            self.C[i] = Ci - l * np.outer(Cx, Cx) / (1 + l * xe @ Cx)
            self.theta[i] = self.theta[i] + l * self.C[i] @ xe * (ys - xe @ self.theta[i])
        return self

    def partial_fit(self, X, y):
        for x, t in zip(np.atleast_2d(X), np.atleast_1d(y)):
            self.partial_fit_one(x, t)
        return self

    # ------------------------------------------------------------ prediction
    def predict_scaled(self, X, centers_x=None, lam=None):
        xs = self._sx(X)
        if lam is None:
            lam = self._lam(xs, self.centers[:, :-1] if centers_x is None else centers_x)
        Xe = np.hstack([np.ones((len(xs), 1)), xs])
        return (lam * (Xe @ self.theta.T)).sum(1)

    def predict(self, X):
        return self.ylo + self.ysp * self.predict_scaled(X)

    @property
    def n_rules(self):
        return len(self.centers)

    def centers_x_original(self):
        return self.xlo + self.centers[:, :-1] * self.xsp
