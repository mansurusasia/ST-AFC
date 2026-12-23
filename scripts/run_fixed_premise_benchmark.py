"""Closest fixed-rule benchmark: ANFIS with fixed premises.

ANFIS is trained once at the first test origin (hybrid learning, as the frozen
ANFIS benchmark). Its membership functions, and therefore the wording of its
rules, are then held fixed, and at every ST-AFC update only the linear
consequents are re-estimated by least squares on all data known at that origin
(the least-squares step of Jang's hybrid learning; a fuzzy basis function
expansion with fixed membership functions in the sense of Wang and Mendel).

It differs from ST-AFC only in where the fixed rules sit: here they produce the
forecast themselves, while in ST-AFC they correct a separate base forecast.

Outputs results/stafc/fixed_premise/results.json and predictions_<case>.csv.

    python scripts/run_fixed_premise_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy.baselines import ANFISRegressor  # noqa: E402
from neurofuzzy.monthly import RatioModel, diebold_mariano, ml_matrix, noninferiority_p, r2  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402

NAME = "ANFIS (fixed premises)"
OUT = Path("results/stafc/fixed_premise")
STAFC_FROZEN = "ST-AFC + ridge"
STAFC_ADAPTIVE = {"pjme_h3": "ST-AFC + ridge+HW combo", "pjm_h13": "ST-AFC + Holt-Winters"}


def fixed_premise_forecasts(S, h, first, every):
    """Premises learned once at the first origin; consequents re-estimated at each update."""
    pos = S["pos"].to_numpy()
    mdl = RatioModel("ANFIS", ANFISRegressor()).fit(S[pos + h <= pos[first]])
    a = mdl.est.m
    centers0, sig0 = a.centers_.copy(), a.log_sigmas_.copy()
    Xref = ml_matrix(S[pos + h <= pos[first]])
    q = np.quantile(Xref, [1 / 6, 0.5, 5 / 6], axis=0)
    width = np.maximum((q[2] - q[0]) / 4, 1e-6)
    lab = np.abs((a.centers_ * mdl.sd + mdl.mu)[:, None, :] - q[None]).argmin(axis=1)
    words0 = {tuple(r) for r in lab}

    n = len(S) - first
    starts = list(range(0, n, every))
    preds, deployed, described, words = np.empty(n), [], [], []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        i = first + s
        known = S[pos + h <= pos[i]]
        X = (ml_matrix(known) - mdl.mu) / mdl.sd
        a.fit_consequents(X, known["y"].to_numpy() / known["y_same_month_ly"].to_numpy())
        assert np.array_equal(a.centers_, centers0) and np.array_equal(a.log_sigmas_, sig0)
        blk = S.iloc[first + s: first + e]
        preds[s:e] = mdl.predict(blk)
        Xb = (ml_matrix(blk) - mdl.mu) / mdl.sd
        deployed.append(a.predict(Xb))
        p = a.get_params()
        a.centers_ = (q[lab, np.arange(q.shape[1])] - mdl.mu) / mdl.sd
        a.log_sigmas_ = np.log(np.tile(width / mdl.sd, (a.n_rules, 1)))
        described.append(a.predict(Xb))
        a.set_params(p)
        words.append({tuple(r) for r in np.abs((a.centers_ * mdl.sd + mdl.mu)[:, None, :] - q[None]).argmin(axis=1)})
    changes = sum(w != words0 for w in words)
    wording = {"n_rules": int(a.n_rules), "n_updates": len(starts), "wording_changes": int(changes),
               "wording_description_vs_deployed_R2": r2(np.concatenate(deployed), np.concatenate(described))}
    return preds, wording


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, res = {}, {}
    for case in ("pjme_h3", "pjm_h13"):
        cfg = CASES[case]
        S, _, shifted = build(case, cfg, cache)
        h, every = cfg["h"], cfg["every"]
        first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
        P = pd.read_csv(f"results/stafc/adaptive/{case}/predictions.csv", index_col=0, parse_dates=True)
        assert P.index.equals(S.index[first:])
        p, wording = fixed_premise_forecasts(S, h, first, every)
        y = P["actual"].to_numpy()
        e = p - y
        r = {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
             "MAPE_%": float(np.mean(np.abs(e) / y) * 100), "wording": wording}
        for label, col in (("STAFC_frozen_ridge", STAFC_FROZEN), ("STAFC_adaptive", STAFC_ADAPTIVE[case]),
                           ("ANFIS_refit", "ANFIS (refit)"), ("ANFIS_frozen", "ANFIS (frozen)")):
            ec = P[col].to_numpy() - y
            r[f"{label}_MAE"] = float(np.abs(ec).mean())
            r[f"DM_p_{label}_vs_this"] = diebold_mariano(ec, e, h)
            r[f"{label}_noninferior_p_5pct"] = noninferiority_p(ec, e, h, 0.05)
        if shifted is not None:
            S_sh, _ = shifted
            p_sh, _ = fixed_premise_forecasts(S_sh, h, first, every)
            win = (S_sh.index[first:] >= "2015-07-01") & (S_sh.index[first:] < "2016-07-01")
            r["synthetic_step_MAE"] = float(np.abs(p_sh - S_sh["y"].to_numpy()[first:])[win].mean())
        P[NAME] = p
        P[["actual", NAME]].to_csv(OUT / f"predictions_{case}.csv")
        res[case] = r
        print(case, json.dumps(r, indent=1, default=float))
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
