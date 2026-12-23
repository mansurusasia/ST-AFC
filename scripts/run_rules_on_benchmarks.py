"""ST-AFC layer on top of the remaining retrained benchmarks (robustness check).

Bases: retrained ANFIS, PSO-ANFIS and LSTM. Each gets the same ST-AFC procedure as the
adaptive-base study: rule penalty and half-life chosen on the validation period only,
then the test is scored once. Test-period base forecasts are reused from the comparison
run (same model, data and refit schedule); validation-period forecasts are computed here
with the same refit rule (the LSTM is warm-started across refits, as in that run).

    python scripts/run_rules_on_benchmarks.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy.baselines import LSTMModel, anfis_model, pso_anfis_model  # noqa: E402
from neurofuzzy.monthly import diebold_mariano, noninferiority_p, r2  # noqa: E402
from run_adaptive_base_study import HALF_LIFE, MARGIN, VAL_START, tune  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402
from run_stafc_study import run_stafc, stability  # noqa: E402

RUN = ("pjme_h3", "pjm_h13")


def stream(S, h, first, every, factory, warm, test_pred):
    pos = S["pos"].to_numpy()
    pred, model = np.full(first, np.nan), None
    for i in range(first):
        known = pos + h <= pos[i]
        if known.sum() < 36:
            continue
        if model is None or (i - first) % every == 0:
            if model is None or not warm:
                model = factory()
            model.fit(S[known])
        pred[i] = model.predict(S.iloc[[i]])[0]
    return np.concatenate([pred, np.asarray(test_pred, float)])


def run_case(case, cfg, cache, root):
    S, _, _ = build(case, cfg, cache)
    h, every, k, ds = cfg["h"], cfg["every"], cfg["k"], cfg["ds"]
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    fv = int(np.where(S.index >= pd.Timestamp(VAL_START[ds]))[0][0])
    y = S["y"].to_numpy()
    P = pd.read_csv(root / "adaptive_strong" / case / "predictions.csv", index_col=0, parse_dates=True)
    bases = {"ANFIS (refit)": (anfis_model, False), "PSO-ANFIS (refit)": (pso_anfis_model, False),
             "LSTM (refit)": (lambda: LSTMModel(cfg["L"]), True)}
    res = {"case": case, "bases": {}}
    for name, (f, warm) in bases.items():
        bp = stream(S, h, first, every, f, warm, P[name])
        assert not np.isnan(bp[fv:]).any(), name
        best, vmae, grid = tune(S, h, first, fv, bp, every, k, HALF_LIFE[ds])
        o = run_stafc(S, h, first, bp, y / bp - 1, every, k, **best)
        col = f"ST-AFC + {name}"
        P[col] = o["pred"]
        eb, es = (P[name] - P["actual"]).to_numpy(), (P[col] - P["actual"]).to_numpy()
        res["bases"][name] = {
            "chosen": best, "val_base_MAE": grid["no correction"], "val_stafc_MAE": vmae,
            "test_base_MAE": float(np.abs(eb).mean()), "test_stafc_MAE": float(np.abs(es).mean()),
            "MAE_change_%": (np.abs(es).mean() / np.abs(eb).mean() - 1) * 100,
            "DM_p": diebold_mariano(es, eb, h), "noninferior_p": noninferiority_p(es, eb, h, MARGIN),
            "table_R2": r2(o["corr"], o["table"]), "top2_R2": r2(o["corr"], o["top2"]),
            "stability": stability(o["hist"]),
        }
        r = res["bases"][name]
        print(f"{case} {name:<18s} val {r['val_base_MAE']:.0f}->{r['val_stafc_MAE']:.0f} {best} | "
              f"test {r['test_base_MAE']:.0f}->{r['test_stafc_MAE']:.0f} ({r['MAE_change_%']:+.1f}%, "
              f"DM p {r['DM_p']:.3f}, non-inf p {r['noninferior_p']:.3f})", flush=True)
    mae = {c: float(np.mean(np.abs(P[c] - P["actual"]))) for c in P.columns.drop("actual")}
    res["ranks"] = {c: i + 1 for i, c in enumerate(sorted(mae, key=mae.get))}
    res["MAE"] = mae
    out = root / "rules_on_benchmarks" / case
    out.mkdir(parents=True, exist_ok=True)
    P.to_csv(out / "predictions.csv")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def main():
    root, cache = Path("results/stafc"), {}
    L = ["# ST-AFC on top of retrained ANFIS, PSO-ANFIS and LSTM\n"]
    for case in RUN:
        r = run_case(case, CASES[case], cache, root)
        n = len(r["ranks"])
        L += [f"## {case}\n", "| Base | Base MAE (rank) | + ST-AFC MAE (rank) | change | DM p | non-inf p | table R² | validation choice |",
              "|---|---|---|---|---|---|---|---|"]
        for b, x in r["bases"].items():
            L.append(f"| {b} | {x['test_base_MAE']:.0f} ({r['ranks'][b]}/{n}) | {x['test_stafc_MAE']:.0f} "
                     f"({r['ranks']['ST-AFC + ' + b]}/{n}) | {x['MAE_change_%']:+.1f}% | {x['DM_p']:.3f} | "
                     f"{x['noninferior_p']:.3f} | {x['table_R2']:.3f} | {x['chosen']} |")
        L.append("")
        (root / "rules_on_benchmarks" / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
