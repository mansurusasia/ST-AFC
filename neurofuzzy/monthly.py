"""Monthly / seasonal demand forecasting study: statistical base + fuzzy adjustment.

Research question: can interpretable rules retain forecasting quality when
demand patterns change?

Every forecast is made at an origin month t for target month t+h, using only
information available at t (unless `oracle_weather=True`, which gives the
models the observed target-month temperature as an upper-bound scenario).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from .anfis import ANFIS

FUZZY_INPUTS = ["season_temp", "temp_anom", "growth"]
ERROR_FEEDBACK_INPUTS = ["season_temp", "temp_anom", "recent_err"]
FUZZY_NAMES = {"season_temp": "season", "temp_anom": "temperature anomaly", "growth": "demand growth",
               "recent_err": "recent base error"}
TERMS = ["LOW", "MEDIUM", "HIGH"]
SEASON_TERMS = ["COLD", "MILD", "HOT"]


# ---------------------------------------------------------------- data
PERIODS = {  # freq -> (pandas rule, periods per year, growth window, hours per period)
    "M": ("MS", 12, 3, None),
    "W": ("W-SUN", 52, 4, 168),
}


def aggregate(df: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    """Hourly frame -> regular monthly or weekly means.

    Periods with < 80 % of hours are set to NaN and interpolated if interior, so
    the index stays regular (positions = time steps); incomplete edges are dropped.
    """
    rule, _, _, hours_per = PERIODS[freq]
    g = df[["load", "temperature"]].resample(rule)
    m = g.mean()
    expected = m.index.days_in_month * 24 if hours_per is None else hours_per
    complete = g.size() >= 0.8 * np.asarray(expected)
    m[~complete] = np.nan
    first, last = complete.idxmax(), complete[::-1].idxmax()
    return m.loc[first:last].interpolate(limit_area="inside")


def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    return aggregate(df, "M")


def fit_at_origin(S: pd.DataFrame, h: int, resid: pd.Series, origin: str, **fuzzy_kwargs):
    """Fit the linguistic-rule model on data known at `origin` (for rule snapshots)."""
    pos = S["pos"].to_numpy()
    o = pos[S["origin"].to_numpy() <= pd.Timestamp(origin)].max()
    known = pos + h <= o
    mdl = FuzzyAdjusted(h, linguistic=True, name="Ridge + linguistic rules", **fuzzy_kwargs)
    return mdl.fit(S[known], resid.where(known))


def add_recent_error(S: pd.DataFrame, resid: pd.Series, h: int, k: int = 4) -> pd.DataFrame:
    """Add `recent_err`: mean of the last k base-model errors already *known* at each origin.

    resid[j] = actual/forecast - 1 of the out-of-sample ridge forecast for sample j;
    it is known at origin t only once its target has happened (pos_j + h <= t).
    Positive = the base has recently under-forecast. When the base catches up with
    a shift, this input returns to ~0 and rules keyed on it stop firing.
    """
    pos = S["pos"].to_numpy()
    r = resid.reindex(S.index).to_numpy()
    out = np.full(len(S), np.nan)
    for i, t in enumerate(pos):
        known = np.where((pos + h <= t) & ~np.isnan(r))[0]
        if len(known):
            out[i] = r[known[-k:]].mean()
    S = S.copy()
    S["recent_err"] = out
    return S


def build_samples(
    m: pd.DataFrame, h: int, clim_end: str = "2012-12-31", oracle_weather: bool = False,
    freq: str = "M",
) -> pd.DataFrame:
    """One row per origin period t with features known at t and target y[t+h].

    `y_same_month_ly` is the same period one year earlier (12 months or 52 weeks);
    the temperature climatology is keyed on calendar month in both cases.
    """
    _, L, g, _ = PERIODS[freq]
    assert 1 <= h <= L
    y = m["load"].to_numpy()
    temp = m["temperature"].to_numpy()
    months = m.index.month.to_numpy()
    clim = m.loc[:clim_end].groupby(m.loc[:clim_end].index.month)["temperature"].mean()
    anom = temp - clim.reindex(months).to_numpy()

    rows = []
    for t in range(L + g - 1, len(m) - h):
        tgt = t + h
        rows.append({
            "origin": m.index[t],
            "target_month": m.index[tgt],
            "pos": t,
            "y": y[tgt],
            "y_same_month_ly": y[tgt - L],
            "y_last": y[t],
            "trend": t / L,
            "month": months[tgt],
            "season_temp": clim[months[tgt]],
            "temp_anom": anom[tgt] if oracle_weather else anom[t],
            "target_anom": anom[tgt],  # used only for evaluation (regime split)
            "growth": y[t - g + 1 : t + 1].mean() / y[t - g + 1 - L : t + 1 - L].mean() - 1,
        })
    return pd.DataFrame(rows).set_index("target_month")


def base_matrix(S: pd.DataFrame) -> np.ndarray:
    onehot = np.eye(12)[S["month"].to_numpy() - 1]
    num = S[["y_same_month_ly", "y_last", "trend", "temp_anom"]].to_numpy()
    seasonal_anom = onehot * S[["temp_anom"]].to_numpy()  # month-specific weather slope
    return np.hstack([num, onehot, seasonal_anom])


def ml_matrix(S: pd.DataFrame) -> np.ndarray:
    m = S["month"].to_numpy()
    cyc = np.c_[np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]
    num = S[["y_last", "trend", "season_temp", "temp_anom", "growth"]].to_numpy().copy()
    num[:, 0] /= S["y_same_month_ly"].to_numpy()
    return np.hstack([num, cyc])


# -------------------------------------------------------------- models
class SeasonalNaive:
    name = "Seasonal naive"

    def fit(self, S):
        return self

    def predict(self, S):
        return S["y_same_month_ly"].to_numpy()


class RidgeBase:
    name = "Ridge (statistical)"

    def fit(self, S):
        X = base_matrix(S)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = Ridge(alpha=1.0).fit((X - self.mu) / self.sd, S["y"].to_numpy())
        return self

    def predict(self, S):
        return self.m.predict((base_matrix(S) - self.mu) / self.sd)


class RatioModel:
    """Tree / NN baselines predict y / y_same_month_ly so they can follow level shifts."""

    def __init__(self, name, est):
        self.name, self.est = name, est

    def fit(self, S):
        X = ml_matrix(S)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.est.fit((X - self.mu) / self.sd, S["y"].to_numpy() / S["y_same_month_ly"].to_numpy())
        return self

    def predict(self, S):
        r = self.est.predict((ml_matrix(S) - self.mu) / self.sd)
        return r * S["y_same_month_ly"].to_numpy()


def gbm():
    return RatioModel("Gradient boosting (tree)", HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, min_samples_leaf=5, random_state=0))


def mlp():
    return RatioModel("MLP (neural)", MLPRegressor(
        hidden_layer_sizes=(16,), solver="lbfgs", alpha=1e-2, max_iter=3000, random_state=0))


def oos_base_residuals(S: pd.DataFrame, h: int, min_train: int = 36) -> pd.Series:
    """Out-of-sample relative residual of RidgeBase for each sample.

    Residual for origin t uses a ridge fitted only on samples whose target is
    known at t, so the fuzzy layer learns from honest forecast errors.
    """
    pos = S["pos"].to_numpy()
    out = pd.Series(np.nan, index=S.index)
    for i, t in enumerate(pos):
        known = S[pos + h <= t]
        if len(known) < min_train:
            continue
        b = RidgeBase().fit(known).predict(S.iloc[[i]])[0]
        out.iloc[i] = S["y"].iloc[i] / b - 1
    return out


@dataclass
class FuzzyAdjusted:
    """Ridge base forecast x (1 + fuzzy adjustment). Zero-order TS rules on 3 readable inputs."""

    h: int
    n_rules: int = 4
    linguistic: bool = False  # deploy the linguistic (rounded, labelled) rule base itself
    name: str = "Ridge + fuzzy adjustment"
    inputs: tuple = tuple(FUZZY_INPUTS)
    half_life: float | None = None  # recency weighting of past errors, in periods

    def fit(self, S, resid: pd.Series):
        self.base = RidgeBase().fit(S)
        cols = list(self.inputs)
        ok = (resid.reindex(S.index).notna() & S[cols].notna().all(axis=1)).to_numpy()
        Z = S.loc[ok, cols].to_numpy()
        r = resid.reindex(S.index).to_numpy()[ok]
        p = S.loc[ok, "pos"].to_numpy()
        sw = None if self.half_life is None else 0.5 ** ((p.max() - p) / self.half_life)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        Zs = (Z - self.mu) / self.sd
        nv = max(6, len(Zs) // 6)
        self.fz = ANFIS(n_rules=self.n_rules, order=0, epochs=150, lr=0.02, patience=25, ridge=1e-3)
        self.fz.fit(Zs[:-nv], r[:-nv], Zs[-nv:], r[-nv:],
                    sample_weight=None if sw is None else sw[:-nv])
        self.fz.fit_consequents(Zs, r, sw)
        self.Zs_train, self.r_train, self.sw_train = Zs, r, sw
        if self.linguistic:
            self.fz = linguistic_rulebase(self.fz, Zs, r, sample_weight=sw)
        return self

    def standardized(self, S) -> np.ndarray:
        Z = S[list(self.inputs)].to_numpy()
        Z = np.where(np.isnan(Z), self.mu, Z)  # missing recent error -> neutral
        return (Z - self.mu) / self.sd

    def adjustment(self, S):
        return self.fz.predict(self.standardized(S))

    def predict(self, S):
        return self.base.predict(S) * (1 + self.adjustment(S))


# -------------------------------------------------------- interpretability
def term_grid(Zs: np.ndarray):
    """Three linguistic terms per input at the 1/6, 1/2, 5/6 quantiles of training data."""
    q = np.quantile(Zs, [1 / 6, 0.5, 5 / 6], axis=0)  # (3, D)
    width = np.maximum((q[2] - q[0]) / 4, 1e-2)  # neighbouring terms cross at ~0.6
    return q, width


def linguistic_rulebase(fz: ANFIS, Zs: np.ndarray, r: np.ndarray, refit: bool = True,
                        sample_weight=None) -> ANFIS:
    """Snap every rule to LOW/MEDIUM/HIGH terms, merge duplicates, round conclusions."""
    q, width = term_grid(Zs)
    labels = np.abs(fz.centers_[:, None, :] - q[None]).argmin(axis=1)  # (R, D)
    uniq, inv = np.unique(labels, axis=0, return_inverse=True)
    inv = np.ravel(inv)
    lr = ANFIS(n_rules=len(uniq), order=0, ridge=fz.ridge)
    lr.centers_ = q[uniq, np.arange(Zs.shape[1])]
    lr.log_sigmas_ = np.log(np.tile(width, (len(uniq), 1)))
    lr.term_labels_ = uniq
    if refit:
        lr.fit_consequents(Zs, r, sample_weight)
    else:
        lr.consequents_ = np.array([[fz.consequents_[inv == k, 0].mean()] for k in range(len(uniq))])
    lr.consequents_ = np.round(lr.consequents_, 3)  # 0.1 % resolution
    return lr


def describe_rules(fz: ANFIS, inputs=FUZZY_INPUTS) -> list[str]:
    out = []
    for k, lab in enumerate(fz.term_labels_):
        parts = []
        for j, name in enumerate(inputs):
            terms = SEASON_TERMS if name == "season_temp" else TERMS
            parts.append(f"{FUZZY_NAMES[name]} is {terms[lab[j]]}")
        adj = fz.consequents_[k, 0] * 100
        out.append(f"R{k + 1}: IF {' AND '.join(parts)} THEN adjust base forecast by {adj:+.1f}%")
    return out


def r2(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(1 - np.sum((a - b) ** 2) / (np.sum((a - a.mean()) ** 2) + 1e-12))


# ----------------------------------------------------------- evaluation
MODEL_NAMES = [
    "Seasonal naive", "Ridge (statistical)", "Gradient boosting (tree)", "MLP (neural)",
    "Ridge + fuzzy adjustment", "Ridge + linguistic rules",
]


def make_models(h, fuzzy_kwargs=None):
    kw = fuzzy_kwargs or {}
    return [SeasonalNaive(), RidgeBase(), gbm(), mlp(),
            FuzzyAdjusted(h, **kw), FuzzyAdjusted(h, linguistic=True, name="Ridge + linguistic rules", **kw)]


def rolling_forecast(S: pd.DataFrame, h: int, test_start: str, refit: bool = True,
                     refit_every: int = 1, resid: pd.Series | None = None, fuzzy_kwargs=None,
                     only: list[str] | None = None):
    """Forecast every target period >= test_start. Returns predictions and latencies.

    With refit=True, models are refit every `refit_every` origins on data known at
    that origin; in between, the latest fitted models are reused (no look-ahead).
    `only` restricts evaluation to the named models.
    """
    names = [n for n in MODEL_NAMES if only is None or n in only]
    resid = oos_base_residuals(S, h) if resid is None else resid
    test_idx = np.where(S.index >= pd.Timestamp(test_start))[0]
    preds = {n: np.full(len(test_idx), np.nan) for n in names}
    fit_ms = {n: [] for n in names}
    pred_ms = {n: [] for n in names}
    pos = S["pos"].to_numpy()
    fixed = None
    for k, i in enumerate(test_idx):
        origin = pos[i]
        if fixed is None or (refit and k % refit_every == 0):
            train = S[pos + h <= origin]
            # residual stream must also be known at origin
            res_known = resid.where(pos + h <= origin)
            fixed = []
            for mdl in [m for m in make_models(h, fuzzy_kwargs) if m.name in names]:
                t0 = time.perf_counter()
                mdl.fit(train, res_known) if isinstance(mdl, FuzzyAdjusted) else mdl.fit(train)
                fit_ms[mdl.name].append((time.perf_counter() - t0) * 1e3)
                fixed.append(mdl)
        for mdl in fixed:
            t0 = time.perf_counter()
            preds[mdl.name][k] = mdl.predict(S.iloc[[i]])[0]
            pred_ms[mdl.name].append((time.perf_counter() - t0) * 1e3)
    P = pd.DataFrame(preds, index=S.index[test_idx])
    P.insert(0, "actual", S["y"].iloc[test_idx].to_numpy())
    lat = {n: {"fit_ms": float(np.mean(fit_ms[n])), "predict_ms": float(np.mean(pred_ms[n]))}
           for n in names}
    return P, lat, fixed


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int) -> float:
    """Two-sided DM p-value (absolute-error loss, HAC variance, Harvey small-sample fix)."""
    from scipy import stats

    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan")
    dm = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(dm), df=n - 1))


def noninferiority_p(e_new: np.ndarray, e_ref: np.ndarray, h: int, margin: float = 0.05) -> float:
    """One-sided p-value for H0: MAE(new) >= (1 + margin) * MAE(ref).

    Small p means the new model is no more than `margin` worse than the reference
    (DM-style HAC variance with the Harvey small-sample fix).
    """
    from scipy import stats

    d = np.abs(e_new) - (1 + margin) * np.abs(e_ref)
    n, dbar = len(d), d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan")
    t = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stats.t.cdf(t, df=n - 1))


def errors(P: pd.DataFrame, mask=None, h: int = 1, ref: str = "Ridge (statistical)") -> dict:
    P = P if mask is None else P[mask]
    out = {}
    for n in [m for m in MODEL_NAMES if m in P.columns]:
        e = P[n] - P["actual"]
        out[n] = {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e**2).mean())),
                  "MAPE_%": float((e.abs() / P["actual"]).mean() * 100)}
        if n != ref and len(P) > 10:
            out[n][f"DM_p_vs_ridge"] = diebold_mariano(
                (P[n] - P["actual"]).to_numpy(), (P[ref] - P["actual"]).to_numpy(), h)
        else:
            out[n]["DM_p_vs_ridge"] = "-"
    return out


def fidelity(models: list, S_test: pd.DataFrame, S_train: pd.DataFrame) -> dict:
    """Rule fidelity with models trained once (fixed origin), evaluated on test inputs.

    * intrinsic: how well the readable linguistic rules reproduce the deployed
      fuzzy adjustment (same model, snapped to terms, conclusions not refit);
    * post-hoc: how well a 4-rule fuzzy surrogate, fitted to mimic the gradient-
      boosting model's adjustment over the ridge base, reproduces it on new data.
    """
    fa = next(m for m in models if m.name == "Ridge + fuzzy adjustment")
    snapped = linguistic_rulebase(fa.fz, fa.Zs_train, fa.r_train, refit=False)
    Zte = fa.standardized(S_test)
    full, read = fa.fz.predict(Zte), snapped.predict(Zte)

    g = next(m for m in models if m.name == "Gradient boosting (tree)")
    base = fa.base
    tgt_tr = g.predict(S_train) / base.predict(S_train) - 1
    tgt_te = g.predict(S_test) / base.predict(S_test) - 1
    Ztr = fa.standardized(S_train)
    sur = ANFIS(n_rules=4, order=0, epochs=150, lr=0.02).fit(Ztr, tgt_tr)
    sur_pred = sur.predict(Zte)
    return {
        "intrinsic_rules_vs_deployed_fuzzy": {
            "R2": r2(full, read), "MAE_pct_points": float(np.mean(np.abs(full - read)) * 100),
            "sign_agreement": float(np.mean(np.sign(full) == np.sign(read))),
            "n_readable_rules": int(len(snapped.consequents_)),
        },
        "posthoc_fuzzy_surrogate_vs_gbm": {
            "R2": r2(tgt_te, sur_pred), "MAE_pct_points": float(np.mean(np.abs(tgt_te - sur_pred)) * 100),
            "sign_agreement": float(np.mean(np.sign(tgt_te) == np.sign(sur_pred))),
        },
    }
