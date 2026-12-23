"""Compare ST-AFC with existing forecasting algorithms under the same protocol.

Existing algorithms (each refit at every ST-AFC update, i.e. monthly / 4-weekly,
and the ML ones also trained once and frozen):
  ANFIS (first-order, hybrid learning), PSO-ANFIS, LightGBM, LSTM (NumPy),
  Holt-Winters exponential smoothing (refit at every origin).
Non-fuzzy adaptive corrections of the same frozen ridge, same inputs and schedule:
  bias correction (= ST-AFC's baseline rule alone), linear correction.

Requires results/stafc/<case>/predictions.csv from scripts/run_stafc_study.py.

    python scripts/run_existing_comparison.py                 # all four cases
    python scripts/run_existing_comparison.py --cases pjme_h1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy import load_eia_pjm, load_pjme  # noqa: E402
from neurofuzzy.baselines import (  # noqa: E402
    BiasCorrection, HoltWinters, LinearCorrection, LSTMModel, add_lags, anfis_model,
    lightgbm_model, pso_anfis_model,
)
from neurofuzzy.monthly import (  # noqa: E402
    RidgeBase, add_recent_error, aggregate, build_samples, diebold_mariano, to_monthly,
)
from neurofuzzy.stafc import INPUTS  # noqa: E402
from run_stafc_study import base_stream, pjm_windows, pjme_windows  # noqa: E402

CASES = {
    "pjme_h1": dict(ds="pjme", h=1, test="2013-01-01", every=1, k=3, L=12),
    "pjme_h3": dict(ds="pjme", h=3, test="2013-01-01", every=1, k=3, L=12),
    "pjm_h4": dict(ds="pjm", h=4, test="2020-01-01", every=4, k=4, L=26),
    "pjm_h13": dict(ds="pjm", h=13, test="2020-01-01", every=4, k=4, L=26),
}
STAFC_COLS = ["Seasonal naive", "ridge (frozen)", "GBM (frozen)", "MLP (frozen)",
              "ST-AFC + ridge", "ST-AFC + GBM", "ST-AFC + MLP", "Ridge (refit)"]
REF = "ST-AFC + ridge"
SKIP: tuple = ()
ONLY: tuple = ()


def evaluate(S, h, first, factory, every, refit=True, reuse=False):
    """Rolling evaluation; refit on data known at each update origin (or once if frozen)."""
    pos = S["pos"].to_numpy()
    n = len(S) - first
    starts = list(range(0, n, every)) if refit else [0]
    preds, fit_ms, model = np.empty(n), [], None
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        i = first + s
        if model is None or not reuse:
            model = factory()
        t0 = time.perf_counter()
        model.fit(S[pos + h <= pos[i]])
        fit_ms.append((time.perf_counter() - t0) * 1e3)
        preds[s:e] = model.predict(S.iloc[first + s : first + e])
    return preds, float(np.mean(fit_ms))


def run_corrector(S, h, first, bp, err, every, k, corrector):
    pos = S["pos"].to_numpy()
    Sx = add_recent_error(S, pd.Series(err, index=S.index), h, k=k)
    Z = Sx[list(INPUTS)].to_numpy().copy()
    usable = ~np.isnan(err) & ~np.isnan(Z[:, 2])
    Z[:, 2] = np.nan_to_num(Z[:, 2], nan=0.0)
    m = corrector.define_terms(Z[(pos + h <= pos[first]) & usable])
    out = []
    for j, i in enumerate(range(first, len(S))):
        if j % every == 0:
            mask = (pos + h <= pos[i]) & usable
            m.update(Z[mask], err[mask], pos[mask])
        out.append(m.correction(Z[[i]])[0])
    return bp[first:] * (1 + np.asarray(out))


def existing_predictions(S, h, first, cfg, series, skip=(), only=()):
    every, L = cfg["every"], cfg["L"]
    preds, lat = {}, {}
    ml = {"ANFIS": anfis_model, "PSO-ANFIS": pso_anfis_model, "LightGBM": lightgbm_model,
          "LSTM": lambda: LSTMModel(L)}
    for name, f in ml.items():
        if name in skip or (only and name not in only):
            continue
        reuse = name == "LSTM"
        for refit in (True, False):
            label = f"{name} ({'refit' if refit else 'frozen'})"
            p, ms = evaluate(S, h, first, f, every, refit=refit, reuse=reuse)
            preds[label], lat[label] = p, ms
            print(f"    {label:<22s} MAE {np.mean(np.abs(p - S['y'].to_numpy()[first:])):8.0f}  fit {ms:7.1f} ms")
    if only:
        return preds, lat
    hw = HoltWinters(series, season=12 if cfg["ds"] == "pjme" else 52, h=h)
    t0 = time.perf_counter()
    preds["Holt-Winters (ETS)"] = hw.predict(S.iloc[first:])
    lat["Holt-Winters (ETS)"] = (time.perf_counter() - t0) * 1e3 / (len(S) - first)
    bp, err, _, _ = base_stream(S, h, first, RidgeBase, every)
    for c in (BiasCorrection(), LinearCorrection()):
        preds[f"ridge (frozen) + {c.name}"] = run_corrector(S, h, first, bp, err, every, cfg["k"], c)
    return preds, lat


def build(case, cfg, cache):
    if cfg["ds"] == "pjme":
        if "pjme" not in cache:
            cache["pjme"] = load_pjme("data")
        m = to_monthly(cache["pjme"])
        S = build_samples(m, cfg["h"], clim_end="2012-12-31")
        sh = cache["pjme"].copy()
        sh.loc["2015-07-01":, "load"] *= 0.92
        m_sh = to_monthly(sh)
        S_sh = add_lags(build_samples(m_sh, cfg["h"], clim_end="2012-12-31"), m_sh["load"].to_numpy(), cfg["L"])
        return add_lags(S, m["load"].to_numpy(), cfg["L"]), m["load"].to_numpy(), (S_sh, m_sh["load"].to_numpy())
    if "pjm" not in cache:
        cache["pjm"] = load_eia_pjm("data")
    w = aggregate(cache["pjm"], "W")
    S = build_samples(w, cfg["h"], clim_end="2019-12-31", freq="W")
    return add_lags(S, w["load"].to_numpy(), cfg["L"]), w["load"].to_numpy(), None


def run_case(case, cfg, cache, out_root):
    S, series, shifted = build(case, cfg, cache)
    h = cfg["h"]
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    print(f"\n=== {case}: {len(S) - first} test periods ===")
    P0 = pd.read_csv(out_root / case / "predictions.csv", index_col=0, parse_dates=True)
    assert P0.index.equals(S.index[first:]) and np.allclose(P0["actual"], S["y"].to_numpy()[first:])
    preds, lat = existing_predictions(S, h, first, cfg, series, SKIP, ONLY)
    prev = None
    if ONLY:  # merge into an earlier full run
        P = pd.read_csv(out_root / case / "predictions_with_existing.csv", index_col=0, parse_dates=True)
        prev = json.loads((out_root / case / "comparison.json").read_text())
        for c, a in prev["accuracy"].items():
            lat.setdefault(c, a["update_ms"])
    else:
        P = P0[["actual"] + STAFC_COLS].copy()
    for k, v in preds.items():
        P[k] = v
    cols = [c for c in P.columns if c != "actual"]

    st = json.loads((out_root / case / "metrics.json").read_text())
    for b in ("ridge", "GBM", "MLP"):
        lat[f"ST-AFC + {b}"] = st["latency"][b]["stafc_update_ms"]

    e_ref = (P[REF] - P["actual"]).to_numpy()
    acc = {}
    for c in cols:
        e = (P[c] - P["actual"]).to_numpy()
        acc[c] = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
                  "MAPE_%": float(np.mean(np.abs(e) / P["actual"]) * 100),
                  "DM_p_STAFC_ridge_vs_this": float("nan") if c == REF else diebold_mariano(e_ref, e, h),
                  "STAFC_ridge_MAE_change_%": (np.abs(e_ref).mean() / np.abs(e).mean() - 1) * 100,
                  "update_ms": lat.get(c, float("nan"))}
    wins = (pjme_windows if cfg["ds"] == "pjme" else pjm_windows)(S, P)
    by_win = {w: {c: float(np.abs(P[c] - P["actual"])[m].mean()) for c in cols} for w, m in wins.items()}

    step = None
    if shifted is not None:
        S_sh, series_sh = shifted
        print("  synthetic step-shift run")
        p_sh, _ = existing_predictions(S_sh, h, first, cfg, series_sh, SKIP, ONLY)
        win = (S_sh.index[first:] >= "2015-07-01") & (S_sh.index[first:] < "2016-07-01")
        y_sh = S_sh["y"].to_numpy()[first:]
        step = {k: float(np.abs(v - y_sh)[win].mean()) for k, v in p_sh.items()}
        step.update(st["synthetic_step_shift"])
        if prev and prev.get("synthetic_step_shift"):
            step = {**prev["synthetic_step_shift"], **step}

    res = {"case": case, "accuracy": acc, "mae_by_window": by_win, "synthetic_step_shift": step}
    out = out_root / case
    P.to_csv(out / "predictions_with_existing.csv")
    (out / "comparison.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def md(res) -> str:
    acc = res["accuracy"]
    order = sorted(acc, key=lambda c: acc[c]["MAE"])
    L = [f"## {res['case']}\n",
         "| Rank | Model | MAE | RMSE | MAPE % | ST-AFC+ridge vs this (MAE) | DM p | update/fit ms |",
         "|---|---|---|---|---|---|---|---|"]
    for r, c in enumerate(order, 1):
        a = acc[c]
        name = f"**{c}**" if c.startswith("ST-AFC") else c
        L.append(f"| {r} | {name} | {a['MAE']:.0f} | {a['RMSE']:.0f} | {a['MAPE_%']:.2f} | "
                 f"{'—' if c == REF else f'{a['STAFC_ridge_MAE_change_%']:+.0f}%'} | "
                 f"{'—' if c == REF else f'{a['DM_p_STAFC_ridge_vs_this']:.3f}'} | {'—' if np.isnan(a['update_ms']) else f'{a['update_ms']:.1f}'} |")
    wins = list(res["mae_by_window"])
    L += ["\n**MAE by period**\n", "| Model | " + " | ".join(wins) + " |", "|---|" + "---|" * len(wins)]
    for c in order:
        L.append(f"| {c} | " + " | ".join(f"{res['mae_by_window'][w][c]:.0f}" for w in wins) + " |")
    if res["synthetic_step_shift"]:
        s = res["synthetic_step_shift"]
        L += ["\n**Synthetic −8 % step, MAE over the following 12 months**\n", "| Model | MAE |", "|---|---|"]
        L += [f"| {k} | {v:.0f} |" for k, v in sorted(s.items(), key=lambda kv: kv[1])]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--root", default="results/stafc")
    ap.add_argument("--only", nargs="*", default=[],
                    help="compute only these model families and merge into an earlier run")
    ap.add_argument("--skip", nargs="*", default=[], help="model families to leave out, e.g. LightGBM")
    args = ap.parse_args()
    global SKIP, ONLY
    SKIP, ONLY = tuple(args.skip), tuple(args.only)
    root, cache, parts = Path(args.root), {}, ["# ST-AFC vs existing algorithms\n"]
    for case in args.cases:
        res = run_case(case, CASES[case], cache, root)
        parts.append(md(res))
        (root / f"comparison_{'_'.join(args.cases)}.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
