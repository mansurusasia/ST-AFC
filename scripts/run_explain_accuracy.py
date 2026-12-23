"""Accuracy vs explanation fidelity for every model (Pareto view).

Explanation fidelity = R² between a model's published rule explanation and its deployed
output on the test period:
  * ST-AFC: its own rule table (0.1 % resolution) vs the deployed correction.
  * Retrained ANFIS / PSO-ANFIS: their own rules read as worded (review checks).
  * Models without rules: the same 28-rule grid fitted after the fact to the model's
    output relative to the seasonal-naive forecast, refitted on ST-AFC's update
    schedule and scored on the next block (the procedure used for the frozen GBM).

    python scripts/run_explain_accuracy.py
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

from neurofuzzy.baselines import LSTMModel, lightgbm_model  # noqa: E402
from neurofuzzy.monthly import SeasonalNaive, add_recent_error, r2  # noqa: E402
from neurofuzzy.stafc import INPUTS, STAFC  # noqa: E402
from run_adaptive_base_study import SEASON, base_streams  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402
from run_rules_on_benchmarks import stream  # noqa: E402

RUN = ("pjme_h3", "pjm_h13")
OUT = Path("results/stafc/explain_accuracy")


def surrogate_refit(S, h, first, every, k, pred):
    pos, y = S["pos"].to_numpy(), S["y"].to_numpy()
    err = y / pred - 1
    Z = add_recent_error(S, pd.Series(err, index=S.index), h, k=k)[list(INPUTS)].to_numpy().copy()
    Z[:, 2] = np.nan_to_num(Z[:, 2], nan=0.0)
    target = pred / SeasonalNaive().predict(S) - 1
    ok = ~np.isnan(target)
    tr = (pos + h <= pos[first]) & ok
    m = STAFC().define_terms(Z[tr])
    nxt = np.empty(len(S) - first)
    for j, i in enumerate(range(first, len(S))):
        if j % every == 0:
            msk = (pos <= pos[i]) & ok
            m.update(Z[msk], target[msk])
        nxt[j] = m.correction(Z[[i]])[0]
    return r2(target[first:], nxt)


def run_case(case, cfg, cache):
    S, series, _ = build(case, cfg, cache)
    h, every, k, ds = cfg["h"], cfg["every"], cfg["k"], cfg["ds"]
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    P = pd.read_csv(f"results/stafc/adaptive_strong/{case}/predictions.csv", index_col=0, parse_dates=True)
    B = base_streams(S, h, first, every, series, SEASON[ds], "hw_" + ds, cache)
    streams = {"Ridge (refit)": B["ridge"], "Holt-Winters (ETS)": B["HW"],
               "ridge+HW combo (no rules)": B["combo"],
               "LightGBM (refit)": stream(S, h, first, every, lightgbm_model, False, P["LightGBM (refit)"]),
               "LSTM (refit)": stream(S, h, first, every, lambda: LSTMModel(cfg["L"]), True, P["LSTM (refit)"])}
    for n, s in streams.items():
        assert np.allclose(s[first:], P[n], rtol=1e-4), n
    fid = {n: surrogate_refit(S, h, first, every, k, s) for n, s in streams.items()}
    rc = json.loads(Path("results/stafc/review_checks/results.json").read_text())[case]
    fid["GBM (frozen)"] = rc["surrogate_GBM"]["refit_next_block_R2"]
    fid["ANFIS (refit)"] = rc["ANFIS (refit)"]["wording_description_vs_deployed_R2"]
    fid["PSO-ANFIS (refit)"] = rc["PSO-ANFIS (refit)"]["wording_description_vs_deployed_R2"]
    m = json.loads(Path(f"results/stafc/{case}/metrics.json").read_text())["fidelity"]
    fid["ST-AFC + ridge"] = m["ridge"]["table_vs_deployed_R2"]
    a = json.loads(Path(f"results/stafc/adaptive/{case}/results.json").read_text())
    fid[a["selected"]] = a["fidelity_selected"]["table_vs_deployed_R2"]
    turnover = {"ANFIS (refit)": rc["ANFIS (refit)"]["wording_turnover_mean"],
                "PSO-ANFIS (refit)": rc["PSO-ANFIS (refit)"]["wording_turnover_mean"],
                "ST-AFC + ridge": 0.0, a["selected"]: 0.0}
    mae = {n: float(np.mean(np.abs(P[n] - P["actual"]))) for n in fid}
    best = min(float(np.mean(np.abs(P[c] - P["actual"]))) for c in P.columns.drop("actual"))
    return {"case": case, "best_MAE_all_models": best, "selected_STAFC": a["selected"],
            "models": {n: {"MAE": mae[n], "MAE_above_best_%": (mae[n] / best - 1) * 100,
                           "explanation_R2": fid[n], "wording_turnover": turnover.get(n)} for n in fid}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, res = {}, {}
    for case in RUN:
        res[case] = run_case(case, CASES[case], cache)
        for n, v in sorted(res[case]["models"].items(), key=lambda x: x[1]["MAE"]):
            print(f"{case} {n:<28s} MAE {v['MAE']:6.0f} (+{v['MAE_above_best_%']:5.1f}%)  R2 {v['explanation_R2']:8.3f}")
        (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
