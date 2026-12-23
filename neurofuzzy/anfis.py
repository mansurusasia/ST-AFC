"""First-order Takagi-Sugeno ANFIS with Gaussian membership functions.

Rules are initialised by k-means clustering (one rule per cluster) instead of a
grid partition, so the rule count stays fixed as inputs are added.

Training uses Jang's hybrid learning:
  * consequent (linear) parameters are solved by regularised least squares,
  * premise (membership-function) parameters are updated by gradient descent (Adam).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class ANFIS:
    n_rules: int = 8
    order: int = 1  # 1 = linear consequents, 0 = constant consequents (most readable)
    epochs: int = 200
    lr: float = 0.01
    ridge: float = 1e-4
    patience: int = 20
    min_sigma: float = 1e-2
    random_state: int | None = 0
    verbose: bool = False

    centers_: np.ndarray = field(init=False, repr=False)
    log_sigmas_: np.ndarray = field(init=False, repr=False)
    consequents_: np.ndarray = field(init=False, repr=False)
    history_: dict = field(init=False, repr=False)

    # ------------------------------------------------------------------ init
    def init_premise(self, X: np.ndarray) -> None:
        """Place one rule per k-means cluster; widths from within-cluster spread."""
        km = KMeans(self.n_rules, n_init=10, random_state=self.random_state).fit(X)
        self.centers_ = km.cluster_centers_.copy()
        global_std = X.std(axis=0) + 1e-6
        sig = np.empty_like(self.centers_)
        for r in range(self.n_rules):
            members = X[km.labels_ == r]
            s = members.std(axis=0) if len(members) > 1 else global_std
            sig[r] = np.where(s > 1e-6, s, global_std)
        self.log_sigmas_ = np.log(np.maximum(sig, self.min_sigma))

    # --------------------------------------------------------------- layers
    def _sigmas(self) -> np.ndarray:
        return np.maximum(np.exp(self.log_sigmas_), self.min_sigma)

    def _log_firing(self, X: np.ndarray, centers=None, log_sigmas=None) -> np.ndarray:
        c = self.centers_ if centers is None else centers
        ls = self.log_sigmas_ if log_sigmas is None else log_sigmas
        s = np.maximum(np.exp(ls), self.min_sigma)
        diff = X[:, None, :] - c[None, :, :]  # (N, R, D)
        return -0.5 * np.sum((diff / s[None]) ** 2, axis=2)  # (N, R)

    @staticmethod
    def _normalise(logw: np.ndarray) -> np.ndarray:
        """Normalised firing strengths via a stable softmax over rules."""
        logw = logw - logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=1, keepdims=True)

    def _design(self, X: np.ndarray, wbar: np.ndarray) -> np.ndarray:
        if self.order == 0:
            return wbar  # (N, R)
        Xa = np.hstack([X, np.ones((len(X), 1))])  # (N, D+1)
        return (wbar[:, :, None] * Xa[:, None, :]).reshape(len(X), -1)  # (N, R*(D+1))

    def _solve_consequents(self, X, y, wbar, sw=None) -> np.ndarray:
        A = self._design(X, wbar)
        reg = self.ridge * np.eye(A.shape[1])
        Aw = A if sw is None else A * (sw / sw.mean())[:, None]
        theta = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)
        return theta.reshape(self.n_rules, -1)

    def _rule_outputs(self, X: np.ndarray) -> np.ndarray:
        if self.order == 0:
            return np.broadcast_to(self.consequents_[:, 0], (len(X), self.n_rules))
        Xa = np.hstack([X, np.ones((len(X), 1))])
        return Xa @ self.consequents_.T  # (N, R)

    # ------------------------------------------------------------- public
    def fit_consequents(self, X: np.ndarray, y: np.ndarray, sample_weight=None) -> "ANFIS":
        """(Weighted) least-squares pass only (PSO fitness, and after each premise step)."""
        wbar = self._normalise(self._log_firing(X))
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.consequents_ = self._solve_consequents(X, y, wbar, sw)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        wbar = self._normalise(self._log_firing(X))
        return np.sum(wbar * self._rule_outputs(X), axis=1)

    def fit(self, X, y, X_val=None, y_val=None, init: bool = True, sample_weight=None) -> "ANFIS":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        sw = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        sw = sw / sw.mean()
        if init:
            self.init_premise(X)
        self.fit_consequents(X, y, sw)

        params = [self.centers_, self.log_sigmas_]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8

        best = (np.inf, None)
        wait = 0
        self.history_ = {"train_rmse": [], "val_rmse": []}

        for epoch in range(1, self.epochs + 1):
            # forward
            wbar = self._normalise(self._log_firing(X))
            f = self._rule_outputs(X)
            yhat = np.sum(wbar * f, axis=1)
            err = yhat - y

            # backward: dL/dlogw_r = dL/dy * wbar_r * (f_r - y)
            g_logw = (2.0 / len(X)) * (sw * err)[:, None] * wbar * (f - yhat[:, None])  # (N, R)
            s = self._sigmas()
            diff = X[:, None, :] - self.centers_[None]  # (N, R, D)
            g_c = np.einsum("nr,nrd->rd", g_logw, diff / s[None] ** 2)
            g_ls = np.einsum("nr,nrd->rd", g_logw, diff**2 / s[None] ** 2)
            grads = [g_c, g_ls]

            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g**2
                mh = m[i] / (1 - b1**epoch)
                vh = v[i] / (1 - b2**epoch)
                p -= self.lr * mh / (np.sqrt(vh) + eps)

            self.fit_consequents(X, y, sw)

            tr = float(np.sqrt(np.average((self.predict(X) - y) ** 2, weights=sw)))
            self.history_["train_rmse"].append(tr)
            monitor = tr
            if X_val is not None:
                monitor = float(np.sqrt(np.mean((self.predict(X_val) - np.ravel(y_val)) ** 2)))
                self.history_["val_rmse"].append(monitor)

            if monitor < best[0] - 1e-7:
                best = (monitor, self.get_params())
                wait = 0
            else:
                wait += 1
            if self.verbose and epoch % 10 == 0:
                print(f"epoch {epoch:4d}  train_rmse={tr:.5f}  monitor={monitor:.5f}")
            if wait >= self.patience:
                break

        if best[1] is not None:
            self.set_params(best[1])
        return self

    # ------------------------------------------------------- param access
    def get_params(self) -> dict:
        return {
            "centers": self.centers_.copy(),
            "log_sigmas": self.log_sigmas_.copy(),
            "consequents": self.consequents_.copy(),
        }

    def set_params(self, p: dict) -> None:
        self.centers_ = p["centers"].copy()
        self.log_sigmas_ = p["log_sigmas"].copy()
        self.consequents_ = p["consequents"].copy()

    def rules(self, feature_names: list[str] | None = None) -> list[str]:
        """Human-readable rule summary (centre ± width per input)."""
        names = feature_names or [f"x{j}" for j in range(self.centers_.shape[1])]
        s = self._sigmas()
        out = []
        for r in range(self.n_rules):
            ante = " AND ".join(
                f"{n}≈{self.centers_[r, j]:.2f}±{s[r, j]:.2f}" for j, n in enumerate(names)
            )
            coef = self.consequents_[r]
            if self.order == 0:
                out.append(f"R{r + 1}: IF {ante} THEN y = {coef[0]:.3f}")
                continue
            cons = " + ".join(f"{coef[j]:.3f}·{n}" for j, n in enumerate(names))
            out.append(f"R{r + 1}: IF {ante} THEN y = {cons} + {coef[-1]:.3f}")
        return out
