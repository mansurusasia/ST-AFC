"""Real demand shifts: COVID-2020 and the 2024-26 load-growth surge, PJM RTO (EIA-930).

Weekly mean demand, horizons 4 weeks (~monthly) and 13 weeks (~seasonal).
Training starts 2015-07; test origins from 2020-01. Models are refit every
4 weeks (rolling) or trained once on data up to 2019-12 (no refit).

    python scripts/run_real_shift_study.py
    python scripts/run_real_shift_study.py --horizons 4 --oracle-weather
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurofuzzy import load_eia_pjm  # noqa: E402
from neurofuzzy.monthly import (  # noqa: E402
    ERROR_FEEDBACK_INPUTS, FUZZY_INPUTS, MODEL_NAMES, add_recent_error, aggregate, build_samples, describe_rules, diebold_mariano, errors,
    fidelity, fit_at_origin, oos_base_residuals, rolling_forecast,
)

WINDOWS = {  # target-period windows (inclusive start, exclusive end)
    "pre-COVID 2020": ("2020-01-01", "2020-03-15"),
    "COVID shock": ("2020-03-15", "2020-07-01"),
    "recovery": ("2020-07-01", "2021-07-01"),
    "normalisation": ("2021-07-01", "2024-01-01"),
    "growth surge": ("2024-01-01", "2027-01-01"),
}
FUZZY_VARIANTS = {
    "baseline": {"inputs": tuple(FUZZY_INPUTS)},
    "recency": {"inputs": tuple(FUZZY_INPUTS), "half_life": 26},
    "error-feedback": {"inputs": tuple(ERROR_FEEDBACK_INPUTS)},
    "both": {"inputs": tuple(ERROR_FEEDBACK_INPUTS), "half_life": 26},
}
SNAPSHOTS = ["2019-12-29", "2020-07-05", "2021-07-04", "2026-11-01"]


def window_mask(index, w):
    a, b = WINDOWS[w]
    return (index >= pd.Timestamp(a)) & (index < pd.Timestamp(b))


def md_table(rows: dict, cols: list[str], fmt="{:.0f}") -> str:
    s = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    for n in MODEL_NAMES:
        cells = [fmt.format(rows[n][c]) if isinstance(rows[n][c], float) else str(rows[n][c]) for c in cols]
        s += f"| {n} | " + " | ".join(cells) + " |\n"
    return s


def run(h: int, args):
    df = load_eia_pjm(args.data_dir)
    w = aggregate(df, "W")
    S = build_samples(w, h, clim_end="2019-12-31", oracle_weather=args.oracle_weather, freq="W")
    print(f"\n=== h = {h} weeks: {len(S)} samples ({S.index.min().date()} → {S.index.max().date()}) ===")
    resid = oos_base_residuals(S, h)
    S = add_recent_error(S, resid, h, k=4)
    fk = FUZZY_VARIANTS[args.fuzzy_variant]

    P, lat, last = rolling_forecast(S, h, args.test_start, refit=True,
                                    refit_every=args.refit_every, resid=resid,
                                    fuzzy_kwargs=fk)
    P_fix, _, fixed = rolling_forecast(S, h, args.test_start, refit=False, resid=resid,
                                       fuzzy_kwargs=fk)

    per_window = {}
    for name, PP in [("rolling", P), ("no_refit", P_fix)]:
        per_window[name] = {
            wname: {n: errors(PP, window_mask(PP.index, wname), h)[n]["MAE"] for n in MODEL_NAMES}
            for wname in WINDOWS
        }
    overall = errors(P, h=h)
    covid = window_mask(P.index, "COVID shock") | window_mask(P.index, "recovery")
    dm_covid = {n: diebold_mariano((P[n] - P["actual"])[covid].to_numpy(),
                                   (P["Ridge (statistical)"] - P["actual"])[covid].to_numpy(), h)
                for n in MODEL_NAMES if n != "Ridge (statistical)"}

    pos = S["pos"].to_numpy()
    first = np.where(S.index >= pd.Timestamp(args.test_start))[0][0]
    fid = fidelity(fixed, S.loc[P.index], S[pos + h <= pos[first]])

    snaps = {}
    for d in SNAPSHOTS:
        mdl = fit_at_origin(S, h, resid, d, **fk)
        snaps[d] = describe_rules(mdl.fz, list(fk['inputs']))

    tag = f"realshift_h{h}{'_oracle' if args.oracle_weather else ''}"
    if args.fuzzy_variant != 'baseline':
        tag += f"_{args.fuzzy_variant}"
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    P.to_csv(out / "predictions.csv")
    P_fix.to_csv(out / "predictions_no_refit.csv")
    res = {"horizon_weeks": h, "n_test": len(P), "oracle_weather": args.oracle_weather,
           "outliers_removed": df.attrs.get("n_outliers_removed"), "overall": overall,
           "mae_by_window": per_window, "dm_p_vs_ridge_covid_and_recovery": dm_covid,
           "fidelity": fid, "latency": lat, "rule_snapshots": snaps}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    def wtable(d):
        rows = {n: {wn: d[wn][n] for wn in WINDOWS} for n in MODEL_NAMES}
        return md_table(rows, list(WINDOWS))

    md = [f"# PJM RTO real-shift study, h = {h} weeks{' (oracle weather)' if args.oracle_weather else ''}\n",
          f"{len(P)} weekly test targets from {args.test_start}; refit every {args.refit_every} weeks. MW.\n",
          "## Overall accuracy (rolling)\n",
          md_table(overall, ["MAE", "RMSE", "MAPE_%", "DM_p_vs_ridge"], "{:.3f}"),
          "\n## MAE by period, rolling refit\n", wtable(per_window["rolling"]),
          "\n## MAE by period, no refit (trained to 2019-12)\n", wtable(per_window["no_refit"]),
          "\n## DM p-value vs ridge, COVID shock + recovery\n",
          "\n".join(f"- {n}: {p:.3f}" for n, p in dm_covid.items()),
          "\n\n## Rule fidelity (no-refit models)\n```json\n" + json.dumps(fid, indent=2) + "\n```\n",
          "## Latency per refit / forecast (ms)\n", md_table(lat, ["fit_ms", "predict_ms"], "{:.1f}"),
          "\n## Linguistic rule snapshots\n"]
    for d, rules in snaps.items():
        md.append(f"**Origin {d}**\n")
        md += [f"- {r}" for r in rules] + [""]
    (out / "summary.md").write_text("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(P.index, P["actual"] / 1000, "k", lw=1.8, label="actual")
        for n in ["Seasonal naive", "Gradient boosting (tree)", "Ridge (statistical)", "Ridge + linguistic rules"]:
            ax.plot(P.index, P[n] / 1000, lw=1, label=n)
        for wn, (a, b) in WINDOWS.items():
            if wn in ("COVID shock", "growth surge"):
                ax.axvspan(pd.Timestamp(a), min(pd.Timestamp(b), P.index.max()), color="grey", alpha=0.12)
        ax.set_ylabel("weekly mean demand (GW)")
        ax.set_title(f"PJM RTO, {h}-week-ahead forecasts (shaded: COVID shock, growth surge)")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(out / "forecast.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)
    print((out / "summary.md").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 13])
    ap.add_argument("--test-start", default="2020-01-01")
    ap.add_argument("--refit-every", type=int, default=4)
    ap.add_argument("--oracle-weather", action="store_true")
    ap.add_argument("--fuzzy-variant", choices=list(FUZZY_VARIANTS), default="baseline",
                    help="rule-layer variant (see scripts/run_recovery_ablation.py)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    for h in args.horizons:
        run(h, args)


if __name__ == "__main__":
    main()
