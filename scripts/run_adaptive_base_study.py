"""ST-AFC on adaptive (retrained) bases, tuned on a validation period only.

Bases (all retrained on data known at each update origin, same schedule as ST-AFC):
  ridge (refit), Holt-Winters (ETS, refit every origin), and their equal-weight combination.
The fuzzy layer is unchanged: 27 fixed rules + baseline, wording fixed at the test start,
only the 28 percentages are updated.

Tuning protocol (no test data used):
  * validation period = the stretch just before the test (PJM East 2010-01..2012-12,
    PJM RTO 2018-07..2019-12);
  * ST-AFC settings (rule penalty, forgetting half-life) and the base are chosen by
    validation MAE; the "validation-selected" model is fixed before the test is scored.

Requires results/stafc/<case>/predictions_with_existing.csv (scripts/run_existing_comparison.py).

    python scripts/run_adaptive_base_study.py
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

from neurofuzzy.monthly import RidgeBase, diebold_mariano, noninferiority_p, r2  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402
from run_stafc_study import run_stafc, stability  # noqa: E402

VAL_START = {"pjme": "2010-01-01", "pjm": "2018-07-01"}
SEASON = {"pjme": 12, "pjm": 52}
HALF_LIFE = {"pjme": 24, "pjm": 104}  # two years, in periods
PENALTIES = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
MARGIN = 0.05  # non-inferiority margin, fixed before scoring the test
BASE_NAMES = {"ridge": "ridge (refit)", "HW": "Holt-Winters", "combo": "ridge+HW combo"}


def ridge_stream(S, h, first, every, min_train=36):
    """Retrained ridge forecasts for every sample, refit on the ST-AFC update grid."""
    pos = S["pos"].to_numpy()
    pred, fitted = np.full(len(S), np.nan), None
    for i in range(len(S)):
        known = pos + h <= pos[i]
        if known.sum() < min_train:
            continue
        if fitted is None or (i - first) % every == 0:
            fitted = RidgeBase().fit(S[known])
        pred[i] = fitted.predict(S.iloc[[i]])[0]
    return pred


def hw_forecasts(series, season, max_h, cache_key, cache):
    """Holt-Winters forecasts 1..max_h steps ahead from every origin t (fitted on y[:t+1])."""
    if cache_key in cache:
        return cache[cache_key]
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(series, float)
    F = np.full((len(y), max_h), np.nan)
    t0 = time.perf_counter()
    for t in range(2 * season + 2, len(y)):
        m = ExponentialSmoothing(y[: t + 1], trend="add", damped_trend=True, seasonal="add",
                                 seasonal_periods=season, initialization_method="estimated").fit()
        F[t] = m.forecast(max_h)
    print(f"  Holt-Winters for {cache_key}: {len(y)} origins in {time.perf_counter() - t0:.0f} s")
    cache[cache_key] = F
    return F


def base_streams(S, h, first, every, series, season, key, cache):
    ridge = ridge_stream(S, h, first, every)
    F = hw_forecasts(series, season, 13, key, cache)
    hw = F[S["pos"].to_numpy(), h - 1]
    return {"ridge": ridge, "HW": hw, "combo": 0.5 * (ridge + hw)}


def tune(S, h, first, fv, bp, every, k, half_life):
    """Pick ST-AFC settings by MAE on the validation rows [fv, first)."""
    y = S["y"].to_numpy()
    err = y / bp - 1
    nval = first - fv
    res = {"no correction": float(np.mean(np.abs(y[fv:first] - bp[fv:first])))}
    best, best_mae = None, np.inf
    for pen in PENALTIES:
        for hl in (None, half_life):
            out = run_stafc(S, h, fv, bp, err, every, k, rule_penalty=pen, half_life=hl)
            m = float(np.mean(np.abs(y[fv:first] - out["pred"][:nval])))
            res[f"penalty={pen}, half_life={hl}"] = m
            if m < best_mae:
                best, best_mae = dict(rule_penalty=pen, half_life=hl), m
    return best, best_mae, res


def run_case(case, cfg, cache, root):
    S, series, shifted = build(case, cfg, cache)
    h, every, k = cfg["h"], cfg["every"], cfg["k"]
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    fv = int(np.where(S.index >= pd.Timestamp(VAL_START[cfg["ds"]]))[0][0])
    y = S["y"].to_numpy()
    print(f"\n=== {case}: validation {first - fv} periods, test {len(S) - first} ===")

    P = pd.read_csv(root / case / "predictions_with_existing.csv", index_col=0, parse_dates=True)
    assert P.index.equals(S.index[first:])
    existing = [c for c in P.columns if c != "actual"]

    bases = base_streams(S, h, first, every, series, SEASON[cfg["ds"]], "hw_" + cfg["ds"], cache)
    # consistency with the earlier comparison run
    assert np.allclose(bases["ridge"][first:], P["Ridge (refit)"], rtol=1e-6)
    assert np.allclose(bases["HW"][first:], P["Holt-Winters (ETS)"], rtol=1e-4)
    assert not np.isnan(bases["HW"][fv:]).any()

    tuning, new_cols, outs, val_mae = {}, {}, {}, {}
    for b, bp in bases.items():
        best, vmae, grid = tune(S, h, first, fv, bp, every, k, HALF_LIFE[cfg["ds"]])
        tuning[b] = {"chosen": best, "val_MAE": vmae, "grid": grid}
        val_mae[b] = vmae
        out = run_stafc(S, h, first, bp, y / bp - 1, every, k, **best)
        outs[b] = out
        new_cols[f"ST-AFC + {BASE_NAMES[b]}"] = out["pred"]
        print(f"  {b:<6s} val: base {grid['no correction']:7.0f} -> ST-AFC {vmae:7.0f} {best}"
              f"   test: base {np.mean(np.abs(y[first:] - bp[first:])):7.0f} -> {np.mean(np.abs(y[first:] - out['pred'])):7.0f}")
    new_cols["ridge+HW combo (no rules)"] = bases["combo"][first:]
    chosen = min(val_mae, key=val_mae.get)
    sel = f"ST-AFC + {BASE_NAMES[chosen]}"
    for c, v in new_cols.items():
        P[c] = v

    # ------------- accuracy and tests
    best_existing = min(existing, key=lambda c: np.mean(np.abs(P[c] - P["actual"])))
    e_best = (P[best_existing] - P["actual"]).to_numpy()
    acc = {}
    for c in P.columns.drop("actual"):
        e = (P[c] - P["actual"]).to_numpy()
        acc[c] = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
                  "MAPE_%": float(np.mean(np.abs(e) / P["actual"]) * 100), "new": c in new_cols}
        if c in new_cols:
            acc[c]["DM_p_vs_best_existing"] = diebold_mariano(e, e_best, h)
            acc[c]["noninferior_p_vs_best_existing"] = noninferiority_p(e, e_best, h, MARGIN)
            acc[c]["MAE_vs_best_existing_%"] = (np.abs(e).mean() / np.abs(e_best).mean() - 1) * 100
    rank = sorted(acc, key=lambda c: acc[c]["MAE"])
    for r, c in enumerate(rank, 1):
        acc[c]["rank"] = r

    # ------------- fidelity / stability of the selected model
    o = outs[chosen]
    fid = {"table_vs_deployed_R2": r2(o["corr"], o["table"]),
           "top2_rules_vs_deployed_R2": r2(o["corr"], o["top2"])}
    stab = stability(o["hist"])

    # ------------- synthetic -8 % step (PJM East)
    step = None
    if shifted is not None:
        S_sh, series_sh = shifted
        b_sh = base_streams(S_sh, h, first, every, series_sh, 12, "hw_pjme_shift", cache)
        win = (S_sh.index[first:] >= "2015-07-01") & (S_sh.index[first:] < "2016-07-01")
        ysh = S_sh["y"].to_numpy()
        step = {"ridge+HW combo (no rules)": float(np.mean(np.abs(ysh[first:] - b_sh["combo"][first:])[win]))}
        for b, bp in b_sh.items():
            out = run_stafc(S_sh, h, first, bp, ysh / bp - 1, every, k, **tuning[b]["chosen"])
            step[f"ST-AFC + {BASE_NAMES[b]}"] = float(np.mean(np.abs(ysh[first:] - out["pred"])[win]))
        prev = json.loads((root / case / "comparison.json").read_text())["synthetic_step_shift"]
        step = {**prev, **step}

    res = {"case": case, "validation_start": VAL_START[cfg["ds"]], "selected": sel,
           "best_existing": best_existing, "margin": MARGIN, "tuning": tuning, "accuracy": acc,
           "fidelity_selected": fid, "stability_selected": stab,
           "latency_update_ms": o["update_ms"], "synthetic_step_shift": step}
    out_dir = root / "adaptive" / case
    out_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_dir / "predictions.csv")
    o["hist"].to_csv(out_dir / "rule_percentages_selected.csv")
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def md(res) -> str:
    acc = res["accuracy"]
    order = sorted(acc, key=lambda c: acc[c]["MAE"])
    L = [f"## {res['case']}\n",
         f"Validation-selected model: **{res['selected']}**. Best existing model: {res['best_existing']}. "
         f"Non-inferiority margin: {res['margin']:.0%} of its MAE.\n",
         "| Rank | Model | MAE | RMSE | MAPE % | vs best existing | DM p | non-inferior p |",
         "|---|---|---|---|---|---|---|---|"]
    for c in order[:12]:
        a = acc[c]
        name = f"**{c}**" if a["new"] else c
        extra = (f"{a['MAE_vs_best_existing_%']:+.1f}% | {a['DM_p_vs_best_existing']:.3f} | "
                 f"{a['noninferior_p_vs_best_existing']:.3f}") if a["new"] else "| |"
        L.append(f"| {a['rank']} | {name} | {a['MAE']:.0f} | {a['RMSE']:.0f} | {a['MAPE_%']:.2f} | {extra} |")
    f, s = res["fidelity_selected"], res["stability_selected"]
    L.append(f"\nSelected model: table R² {f['table_vs_deployed_R2']:.4f}, top-2 rules R² "
             f"{f['top2_rules_vs_deployed_R2']:.3f}, {s['n_updates']} updates, 0 wording changes, "
             f"mean value change {s['mean_abs_change_pp']:.2f} pp, update {res['latency_update_ms']:.2f} ms.")
    L.append("\nValidation MAE (base alone → ST-AFC, chosen settings):\n")
    for b, t in res["tuning"].items():
        L.append(f"- {BASE_NAMES[b]}: {t['grid']['no correction']:.0f} → {t['val_MAE']:.0f} ({t['chosen']})")
    if res["synthetic_step_shift"]:
        L += ["\n**Synthetic −8 % step, MAE over the following 12 months (top 8)**\n", "| Model | MAE |", "|---|---|"]
        L += [f"| {k} | {v:.0f} |" for k, v in sorted(res["synthetic_step_shift"].items(), key=lambda kv: kv[1])[:8]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--root", default="results/stafc")
    args = ap.parse_args()
    root, cache = Path(args.root), {}
    parts = ["# ST-AFC on adaptive bases (validation-tuned)\n"]
    for case in args.cases:
        parts.append(md(run_case(case, CASES[case], cache, root)))
        (root / "adaptive" / "summary.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
