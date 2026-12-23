"""ST-AFC: Stable-Text Adaptive Fuzzy Correction (five-layer zero-order TSK).

A frozen base forecaster is corrected multiplicatively:

    forecast = base(x) * (1 + correction(z))

    correction(z) = c0  +  sum_r  wbar_r(z) * c_r          (zero-order TSK)

Layers:
  1. fuzzification  - Gaussian membership of each input in 3 fixed terms
  2. rule firing    - product of memberships, full 3x3x3 grid = 27 rules
  3. normalisation  - wbar_r = w_r / sum(w)
  4. consequents    - rule percentages c_r, plus an always-on baseline rule c0
  5. output         - weighted sum

Rule *wording* (inputs, terms, membership functions) is fixed once, when the
base forecaster is frozen. Each update only re-estimates the 28 percentages by
penalised least squares on the base model's known errors. Rule consequents are
shrunk towards 0 more strongly than the baseline, so the baseline captures the
common shift and rules capture condition-specific deviations.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

INPUTS = ("season_temp", "temp_anom", "recent_err")
INPUT_NAMES = {"season_temp": "season", "temp_anom": "temperature", "recent_err": "recent base error"}
TERM_LABELS = {
    "season_temp": ("COLD", "MILD", "HOT"),
    "temp_anom": ("COLDER THAN NORMAL", "NORMAL", "WARMER THAN NORMAL"),
    "recent_err": ("OVER-FORECAST", "ON TARGET", "UNDER-FORECAST"),
}


@dataclass
class STAFC:
    rule_penalty: float = 1.0  # ridge penalty on rule percentages
    base_penalty: float = 1e-6  # (almost) free baseline rule
    half_life: float | None = None  # optional forgetting of old errors, in periods

    centers: list = field(init=False, repr=False)
    widths: np.ndarray = field(init=False, repr=False)
    grid: np.ndarray = field(init=False, repr=False)
    c0: float = field(init=False, default=0.0)
    c: np.ndarray = field(init=False, repr=False)

    # ------------------------------------------------------------ wording
    def define_terms(self, Z: np.ndarray) -> "STAFC":
        """Fix the membership functions from data known at freeze time. Called once."""
        Z = np.asarray(Z, dtype=float)
        q = np.quantile(Z[:, 0], [1 / 6, 0.5, 5 / 6])
        sa, se = Z[:, 1].std() + 1e-9, Z[:, 2].std() + 1e-9
        self.centers = [q, np.array([-sa, 0.0, sa]), np.array([-se, 0.0, se])]
        self.widths = np.array([max((q[2] - q[0]) / 4, 1e-3), sa / 2, se / 2])
        self.grid = np.array(list(itertools.product(range(3), repeat=3)))  # (27, 3)
        self.c0, self.c = 0.0, np.zeros(len(self.grid))
        return self

    @property
    def n_rules(self) -> int:
        return len(self.grid) + 1

    def rule_texts(self) -> list[str]:
        """Fixed antecedent text of every rule (identical after every update)."""
        out = ["R0: ALWAYS (baseline)"]
        for k, lab in enumerate(self.grid, start=1):
            parts = [f"{INPUT_NAMES[n]} is {TERM_LABELS[n][lab[j]]}" for j, n in enumerate(INPUTS)]
            out.append(f"R{k}: IF " + " AND ".join(parts))
        return out

    # ------------------------------------------------------------ layers 1-3
    def firing(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        logw = np.zeros((len(Z), len(self.grid)))
        for j in range(3):
            mu = -0.5 * ((Z[:, j, None] - self.centers[j][None, :]) / self.widths[j]) ** 2  # (N, 3)
            logw += mu[:, self.grid[:, j]]
        logw -= logw.max(axis=1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------ layers 4-5
    def correction(self, Z: np.ndarray) -> np.ndarray:
        return self.c0 + self.firing(Z) @ self.c

    def update(self, Z: np.ndarray, r: np.ndarray, pos: np.ndarray | None = None) -> "STAFC":
        """Re-estimate only the 28 percentages (penalised, optionally recency-weighted LS)."""
        W = self.firing(Z)
        A = np.hstack([np.ones((len(W), 1)), W])
        sw = np.ones(len(W))
        if self.half_life is not None and pos is not None:
            sw = 0.5 ** ((pos.max() - pos) / self.half_life)
        Aw = A * sw[:, None]
        pen = np.r_[self.base_penalty, np.full(len(self.grid), self.rule_penalty)]
        theta = np.linalg.solve(Aw.T @ A + np.diag(pen), Aw.T @ np.asarray(r, dtype=float))
        self.c0, self.c = float(theta[0]), theta[1:].copy()
        return self

    # ------------------------------------------------------------ explanation
    def percentages(self, decimals: int = 1) -> np.ndarray:
        """Published rule table: [baseline, rule 1..27] in % at 0.1 % resolution."""
        return np.round(np.r_[self.c0, self.c] * 100, decimals)

    def correction_from_table(self, Z: np.ndarray) -> np.ndarray:
        p = self.percentages() / 100
        return p[0] + self.firing(Z) @ p[1:]

    def explain_top(self, Z: np.ndarray, k: int = 2) -> np.ndarray:
        """Correction reproduced by the baseline plus the k most strongly firing rules."""
        W = self.firing(Z)
        top = np.argsort(-W, axis=1)[:, :k]
        rows = np.arange(len(W))[:, None]
        return self.c0 + (W[rows, top] * self.c[top]).sum(axis=1)

    def rule_table(self, Z_recent: np.ndarray | None = None, top: int | None = None) -> list[str]:
        """Rule text + current percentage; optionally only the rules firing most on Z_recent."""
        texts, pct = self.rule_texts(), self.percentages()
        idx = list(range(len(texts)))
        if Z_recent is not None and top is not None:
            use = self.firing(Z_recent).mean(axis=0)
            idx = [0] + [int(i) + 1 for i in np.argsort(-use)[:top]]
        return [f"{texts[i]} THEN adjust by {pct[i]:+.1f}%" for i in idx]
