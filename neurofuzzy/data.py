"""Load data, build lag/calendar/weather features and do a chronological split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def synthetic_load(days: int = 365, seed: int = 0) -> pd.DataFrame:
    """Hourly synthetic demand (MW) with daily/weekly cycles, temperature and holidays."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    h = idx.hour.to_numpy()
    doy = idx.day_of_year.to_numpy()
    dow = idx.day_of_week.to_numpy()

    temp = (
        18
        - 10 * np.cos(2 * np.pi * (doy - 15) / 365)
        + 5 * np.sin(2 * np.pi * (h - 9) / 24)
        + rng.normal(0, 1.5, len(idx)).cumsum() * 0.05
    )
    daily = 0.6 + 0.25 * np.exp(-((h - 9) ** 2) / 8) + 0.35 * np.exp(-((h - 19) ** 2) / 6)
    weekly = np.where(dow >= 5, 0.85, 1.0)
    holidays = np.isin(doy, [1, 100, 121, 250, 359, 360])
    weather = 0.012 * np.maximum(temp - 22, 0) ** 1.5 + 0.008 * np.maximum(15 - temp, 0) ** 1.3
    load = 1000 * (daily * weekly * np.where(holidays, 0.8, 1.0) + weather)
    load += rng.normal(0, 15, len(idx))
    return pd.DataFrame({"load": load, "temperature": temp, "holiday": holidays.astype(int)}, index=idx)


def load_csv(path: str, time_col: str, load_col: str, temp_col: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[time_col]).set_index(time_col).sort_index()
    out = pd.DataFrame({"load": df[load_col].astype(float)})
    if temp_col:
        out["temperature"] = df[temp_col].astype(float)
    return out.asfreq(pd.infer_freq(out.index) or "h").interpolate(limit=3)


def load_pjme(data_dir: str = "data", temp_json: str | None = "philadelphia_temp_raw.json") -> pd.DataFrame:
    """PJM East hourly load (2002-2018) joined with Philadelphia temperature.

    Both sources use local (US/Eastern) wall-clock time. DST-duplicated hours are
    averaged, missing hours are interpolated (gaps up to 3 h), and US federal
    holidays are flagged.
    """
    from pathlib import Path

    from pandas.tseries.holiday import USFederalHolidayCalendar

    d = Path(data_dir)
    raw = pd.read_csv(d / "PJME_hourly.csv", parse_dates=["Datetime"])
    load = raw.groupby("Datetime")["PJME_MW"].mean().sort_index()
    idx = pd.date_range(load.index.min(), load.index.max(), freq="h")
    out = pd.DataFrame({"load": load.reindex(idx).interpolate(limit=3)})

    if temp_json and (d / temp_json).exists():
        import json

        js = json.loads((d / temp_json).read_text())["hourly"]
        temp = pd.Series(js["temperature_2m"], index=pd.to_datetime(js["time"]), dtype=float)
        temp = temp.groupby(level=0).mean()
        out["temperature"] = temp.reindex(idx).interpolate(limit=3)

    hol = USFederalHolidayCalendar().holidays(idx.min(), idx.max())
    out["holiday"] = idx.normalize().isin(hol).astype(int)
    # keep the regular hourly index so lag shifts stay correct; make_features drops NaN rows
    return out


EIA_CITIES = ["philadelphia", "washington", "chicago", "columbus", "newark"]


def load_eia_pjm(data_dir: str = "data", column: str = "Adjusted demand") -> pd.DataFrame:
    """PJM RTO hourly demand (EIA-930, 2015-07 onward, UTC) + mean of 5 city temperatures.

    Hours outside [0.6, 1.5] x the centred 7-day rolling median are treated as
    reporting errors, set to NaN and interpolated (gaps up to 6 h).
    """
    import json
    from pathlib import Path

    d = Path(data_dir)
    f = d / "eia_pjm_hourly.csv"
    if not f.exists():
        f = d / "eia_pjm_hourly.csv.gz"
    raw = pd.read_csv(f, parse_dates=["utc_time"])
    load = raw.groupby("utc_time")[column].mean().sort_index()
    idx = pd.date_range(load.index.min(), load.index.max(), freq="h")
    load = load.reindex(idx)
    med = load.rolling(24 * 7, center=True, min_periods=24).median()
    bad = (load > 1.5 * med) | (load < 0.6 * med)
    out = pd.DataFrame({"load": load.mask(bad).interpolate(limit=6, limit_area="inside")})
    out.attrs["n_outliers_removed"] = int(bad.sum())

    temps = []
    for c in EIA_CITIES:
        f = d / f"temp_{c}.json"
        if f.exists():
            js = json.loads(f.read_text())["hourly"]
            temps.append(pd.Series(js["temperature_2m"], index=pd.to_datetime(js["time"]), dtype=float))
    if temps:
        out["temperature"] = pd.concat(temps, axis=1).mean(axis=1).reindex(idx).interpolate(limit=3)
    return out


def make_features(
    df: pd.DataFrame,
    horizon: int = 1,
    lags: tuple[int, ...] = (0, 1, 23, 167),
    extra: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Features known at forecast origin t, target = load at t+horizon.

    `lags` are offsets back from the origin: lag 0 = load at t, 23 = load at t-23
    (i.e. same hour yesterday when horizon=1), etc.
    """
    origin_load = df["load"]
    X = pd.DataFrame(index=df.index)
    for L in lags:
        X[f"load_t-{L}"] = origin_load.shift(L)
    target_time = df.index + pd.Timedelta(hours=horizon)
    hour = target_time.hour
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["weekend"] = (target_time.day_of_week >= 5).astype(int)
    if "temperature" in df:
        # assume a temperature forecast is available for the target hour
        X["temp_target"] = df["temperature"].shift(-horizon)
    if "holiday" in df:
        X["holiday"] = df["holiday"].shift(-horizon)
    if extra is not None:
        X = X.join(extra)
    y = df["load"].shift(-horizon).rename("target")
    keep = X.notna().all(axis=1) & y.notna()
    return X[keep], y[keep]


@dataclass
class Split:
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_te: np.ndarray
    y_te: np.ndarray
    index_te: pd.Index
    feature_names: list[str]
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float

    def unscale_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean


def chrono_split(X: pd.DataFrame, y: pd.Series, val: float = 0.15, test: float = 0.15) -> Split:
    """Chronological train/val/test split; standardisation fitted on train only."""
    n = len(X)
    n_te, n_val = int(n * test), int(n * val)
    n_tr = n - n_val - n_te
    Xv, yv = X.to_numpy(float), y.to_numpy(float)
    xm, xs = Xv[:n_tr].mean(0), Xv[:n_tr].std(0) + 1e-9
    ym, ys = yv[:n_tr].mean(), yv[:n_tr].std() + 1e-9
    Z, t = (Xv - xm) / xs, (yv - ym) / ys
    return Split(
        Z[:n_tr], t[:n_tr],
        Z[n_tr : n_tr + n_val], t[n_tr : n_tr + n_val],
        Z[n_tr + n_val :], t[n_tr + n_val :],
        X.index[n_tr + n_val :], list(X.columns), xm, xs, ym, ys,
    )
