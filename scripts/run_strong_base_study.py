"""ST-AFC on stronger adaptive bases, still selected on the validation period only.

Pre-specified before running (2026-12-12), extending run_adaptive_base_study.py:
  candidate bases = the earlier three (retrained ridge, Holt-Winters, ridge+HW combo)
                    + retrained LightGBM
                    + combo3 = equal-weight mean of ridge, HW and LightGBM
                    + combo4 = equal-weight mean of ridge, HW, LightGBM and ANFIS.
  Equal weights only (no weights estimated from data). The ST-AFC tuning grid, the
  validation periods and the 5 % non-inferiority margin are unchanged. The base and
  settings with the lowest validation MAE are fixed before the test is scored.
Caveat: the candidates were chosen after the individual models' test scores were known.

Writes results/stafc/adaptive_strong/<case>/ and results/stafc/adaptive_strong/summary.md.

    python scripts/run_strong_base_study.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy.baselines import anfis_model, lightgbm_model  # noqa: E402
from neurofuzzy.monthly import diebold_mariano, noninferiority_p, r2  # noqa: E402
from run_adaptive_base_study import (  # noqa: E402
    HALF_LIFE, MARGIN, SEASON, VAL_START, base_streams, tune,
)
from run_existing_comparison import CASES, build  # noqa: E402
from run_stafc_study import run_stafc, stability  # noqa: E402

NAMES = {"ridge": "ridge (refit)", "HW": "Holt-Winters", "combo": "ridge+HW combo",
         "gbm": "LightGBM (refit)", "combo3": "ridge+HW+LightGBM combo",
         "combo4": "ridge+HW+LightGBM+ANFIS combo"}


def model_stream(S, h, start, first, every, factory):
    """Retrained-model forecasts from row `start` on, refit on the ST-AFC update grid."""
    pos = S["pos"].to_numpy()
    pred, model = np.full(len(S), np.nan), None
    for i in range(start, len(S)):
        known = pos + h <= pos[i]
        if known.sum() < 36:  # same minimum as the ridge stream
            continue
        if model is None or (i - first) % every == 0:
            model = factory()
            model.fit(S[known])
        pred[i] = model.predict(S.iloc[[i]])[0]
    return pred


def model_stream_reuse(S, h, fv, first, every, factory, test_pred):
    """Validation rows computed here; test rows taken from the earlier comparison run,
    which used the same model, data and refit schedule."""
    pred = model_stream(S.iloc[: first], h, 0, first, every, factory)
    return np.concatenate([pred, np.asarray(test_pred, float)])


def strong_streams(S, h, first, fv, every, series, season, key, cache, P):
    b = base_streams(S, h, first, every, series, season, key, cache)
    b["gbm"] = model_stream_reuse(S, h, fv, first, every, lightgbm_model, P["LightGBM (refit)"])
    anfis = model_stream_reuse(S, h, fv, first, every, anfis_model, P["ANFIS (refit)"])
    b["combo3"] = (b["ridge"] + b["HW"] + b["gbm"]) / 3
    b["combo4"] = (b["ridge"] + b["HW"] + b["gbm"] + anfis) / 4
    return b, anfis


def run_case(case, cfg, cache, root):
    S, series, shifted = build(case, cfg, cache)
    h, every, k = cfg["h"], cfg["every"], cfg["k"]
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    fv = int(np.where(S.index >= pd.Timestamp(VAL_START[cfg["ds"]]))[0][0])
    y = S["y"].to_numpy()
    print(f"\n=== {case}: validation {first - fv}, test {len(S) - first} ===")

    P = pd.read_csv(root / "adaptive" / case / "predictions.csv", index_col=0, parse_dates=True)
    bases, anfis = strong_streams(S, h, first, fv, every, series, SEASON[cfg["ds"]], "hw_" + cfg["ds"], cache, P)
    assert not np.isnan(bases["combo4"][fv:]).any()

    tuning, outs, val_mae, new_cols = {}, {}, {}, {}
    for b, bp in bases.items():
        best, vmae, grid = tune(S, h, first, fv, bp, every, k, HALF_LIFE[cfg["ds"]])
        tuning[b] = {"chosen": best, "val_MAE": vmae, "val_base_MAE": grid["no correction"]}
        val_mae[b] = vmae
        out = run_stafc(S, h, first, bp, y / bp - 1, every, k, **best)
        outs[b] = out
        if b in ("gbm", "combo3", "combo4"):
            new_cols[f"ST-AFC + {NAMES[b]}"] = out["pred"]
            new_cols[f"{NAMES[b]} (no rules)" if b != "gbm" else "_"] = bp[first:]
        print(f"  {b:<7s} val {grid['no correction']:7.0f} -> {vmae:7.0f} {best}  "
              f"test {np.mean(np.abs(y[first:] - bp[first:])):7.0f} -> {np.mean(np.abs(y[first:] - out['pred'])):7.0f}")
    new_cols.pop("_", None)
    chosen = min(val_mae, key=val_mae.get)
    sel = f"ST-AFC + {NAMES[chosen]}"
    for c, v in new_cols.items():
        P[c] = v

    old = json.loads((root / "adaptive" / case / "results.json").read_text())
    existing = [c for c in P.columns if c != "actual" and c not in new_cols and not old["accuracy"].get(c, {}).get("new")]
    best_existing = min(existing, key=lambda c: np.mean(np.abs(P[c] - P["actual"])))
    e_best = (P[best_existing] - P["actual"]).to_numpy()
    e_combo = (P["ridge+HW combo (no rules)"] - P["actual"]).to_numpy()
    acc = {}
    for c in P.columns.drop("actual"):
        e = (P[c] - P["actual"]).to_numpy()
        acc[c] = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
                  "MAPE_%": float(np.mean(np.abs(e) / P["actual"]) * 100),
                  "new": c in new_cols or bool(old["accuracy"].get(c, {}).get("new"))}
        if acc[c]["new"]:
            acc[c]["MAE_vs_best_existing_%"] = (np.abs(e).mean() / np.abs(e_best).mean() - 1) * 100
            acc[c]["DM_p_vs_best_existing"] = diebold_mariano(e, e_best, h)
            acc[c]["noninferior_p_vs_best_existing"] = noninferiority_p(e, e_best, h, MARGIN)
            acc[c]["DM_p_vs_ridgeHW_combo"] = diebold_mariano(e, e_combo, h) if c != "ridge+HW combo (no rules)" else None
    for r, c in enumerate(sorted(acc, key=lambda c: acc[c]["MAE"]), 1):
        acc[c]["rank"] = r

    o, bsel = outs[chosen], bases[chosen][first:]
    es, eb = y[first:] - o["pred"], y[first:] - bsel
    vs_own = {"MAE_change_%": (np.abs(es).mean() / np.abs(eb).mean() - 1) * 100,
              "DM_p": diebold_mariano(es, eb, h), "noninferior_p": noninferiority_p(es, eb, h, MARGIN)}
    res = {"case": case, "selected": sel, "best_existing": best_existing, "tuning": tuning,
           "accuracy": acc, "selected_vs_own_base": vs_own,
           "fidelity_selected": {"table_vs_deployed_R2": r2(o["corr"], o["table"]),
                                 "top2_rules_vs_deployed_R2": r2(o["corr"], o["top2"])},
           "stability_selected": stability(o["hist"]), "latency_update_ms": o["update_ms"]}
    out_dir = root / "adaptive_strong" / case
    out_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_dir / "predictions.csv")
    o["hist"].to_csv(out_dir / "rule_percentages_selected.csv")
    (out_dir / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def md(res):
    acc = res["accuracy"]
    L = [f"## {res['case']}\n", f"Validation-selected: **{res['selected']}**. Best existing: {res['best_existing']}.\n",
         "| Rank | Model | MAE | vs best existing | DM p | non-inf p |", "|---|---|---|---|---|---|"]
    for c in sorted(acc, key=lambda c: acc[c]["MAE"])[:12]:
        a = acc[c]
        x = (f"{a['MAE_vs_best_existing_%']:+.1f}% | {a['DM_p_vs_best_existing']:.3f} | "
             f"{a['noninferior_p_vs_best_existing']:.3f}") if a["new"] else " | | "
        L.append(f"| {a['rank']} | {'**' + c + '**' if a['new'] else c} | {a['MAE']:.0f} | {x} |")
    v, f, s = res["selected_vs_own_base"], res["fidelity_selected"], res["stability_selected"]
    L.append(f"\nSelected vs its own base without rules: {v['MAE_change_%']:+.1f}% (DM p {v['DM_p']:.2f}, "
             f"non-inf p {v['noninferior_p']:.3f}). Table R² {f['table_vs_deployed_R2']:.4f}, top-2 R² "
             f"{f['top2_rules_vs_deployed_R2']:.3f}, {s['n_updates']} updates.\n")
    L.append("Validation MAE, base → ST-AFC:\n")
    L += [f"- {NAMES[b]}: {t['val_base_MAE']:.0f} → {t['val_MAE']:.0f} ({t['chosen']})" for b, t in res["tuning"].items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--root", default="results/stafc")
    a = ap.parse_args()
    root, cache, parts = Path(a.root), {}, ["# ST-AFC on stronger adaptive bases (validation-selected)\n"]
    for case in a.cases:
        parts.append(md(run_case(case, CASES[case], cache, root)))
        (root / "adaptive_strong" / "summary.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
