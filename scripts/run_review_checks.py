"""Extra analyses requested by the (simulated) peer review.

1. Post-hoc surrogate of the frozen GBM, fitted three ways:
   once on pre-test data (as before), refitted on ST-AFC's update schedule and
   scored on the next block, and fitted on the whole test period (upper bound).
2. Wording turnover and wording-level fidelity of the retrained ANFIS / PSO-ANFIS
   benchmarks: each rule centre is snapped to LOW / MEDIUM / HIGH terms that are
   fixed at the first test origin.
3. Non-inferiority (5 % margin) of ST-AFC against its own frozen base.
4. Share of the ST-AFC correction carried by the baseline rule R0 vs the grid rules.

    python scripts/run_review_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy import load_eia_pjm, load_pjme  # noqa: E402
from neurofuzzy.baselines import ANFISRegressor  # noqa: E402
from neurofuzzy.monthly import (  # noqa: E402
    RatioModel, SeasonalNaive, add_recent_error, aggregate, build_samples, gbm, ml_matrix,
    noninferiority_p, r2, to_monthly,
)
from neurofuzzy.stafc import INPUTS, STAFC  # noqa: E402
from run_stafc_study import BASES, base_stream, run_stafc  # noqa: E402

CASES = {
    "pjme_h1": dict(ds="pjme", h=1, test="2013-01-01", every=1, k=3),
    "pjme_h3": dict(ds="pjme", h=3, test="2013-01-01", every=1, k=3),
    "pjm_h4": dict(ds="pjm", h=4, test="2020-01-01", every=4, k=4),
    "pjm_h13": dict(ds="pjm", h=13, test="2020-01-01", every=4, k=4),
}
ML_NAMES = ["last load ratio", "trend", "normal temp", "temp anomaly", "growth", "month sin", "month cos"]
OUT = Path("results/stafc/review_checks")


def samples(cfg, cache):
    if cfg["ds"] == "pjme":
        cache.setdefault("pjme", load_pjme("data"))
        return build_samples(to_monthly(cache["pjme"]), cfg["h"], clim_end="2012-12-31")
    cache.setdefault("pjm", load_eia_pjm("data"))
    return build_samples(aggregate(cache["pjm"], "W"), cfg["h"], clim_end="2019-12-31", freq="W")


# ------------------------------------------------------------------ 1. surrogate
def surrogate(S, cfg, first, P):
    h, every, pos = cfg["h"], cfg["every"], S["pos"].to_numpy()
    bp, err, _, _ = base_stream(S, h, first, gbm, every)
    assert np.allclose(bp[first:], P["GBM (frozen)"].to_numpy())
    Sx = add_recent_error(S, pd.Series(err, index=S.index), h, k=cfg["k"])
    Z = Sx[list(INPUTS)].to_numpy().copy()
    Z[:, 2] = np.nan_to_num(Z[:, 2], nan=0.0)
    target = bp / SeasonalNaive().predict(S) - 1
    ok = ~np.isnan(target)
    tr = (pos + h <= pos[first]) & ok
    once = STAFC().define_terms(Z[tr]).update(Z[tr], target[tr])
    r_once = r2(target[first:], once.correction(Z[first:]))
    # refitted on the ST-AFC schedule: model outputs are known for every origin up to i
    m = STAFC().define_terms(Z[tr])
    nxt = np.empty(len(S) - first)
    for k, i in enumerate(range(first, len(S))):
        if k % every == 0:
            msk = (pos <= pos[i]) & ok
            m.update(Z[msk], target[msk])
        nxt[k] = m.correction(Z[[i]])[0]
    r_refit = r2(target[first:], nxt)
    full = STAFC().define_terms(Z[tr]).update(Z[first:], target[first:])
    r_full = r2(target[first:], full.correction(Z[first:]))
    return {"once_pretest_R2": r_once, "refit_next_block_R2": r_refit, "whole_test_insample_R2": r_full}


# ------------------------------------------------------------------ 2. ANFIS wording
def anfis_wording(S, cfg, first, pso):
    h, every, pos = cfg["h"], cfg["every"], S["pos"].to_numpy()
    Xref = ml_matrix(S[pos + h <= pos[first]])
    q = np.quantile(Xref, [1 / 6, 0.5, 5 / 6], axis=0)  # fixed LOW/MEDIUM/HIGH centres
    width = np.maximum((q[2] - q[0]) / 4, 1e-6)
    n = len(S) - first
    starts = list(range(0, n, every))
    prev, turn, turn_no_trend, fid_pred, fid_true, preds = None, [], [], [], [], np.empty(n)
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        i = first + s
        mdl = RatioModel("ANFIS", ANFISRegressor(pso=pso)).fit(S[pos + h <= pos[i]])
        a = mdl.est.m
        c_orig = a.centers_ * mdl.sd + mdl.mu  # (R, D) in feature units
        lab = np.abs(c_orig[:, None, :] - q[None]).argmin(axis=1)  # (R, D)
        rules = {tuple(r) for r in lab}
        rules_nt = {tuple(np.delete(r, 1)) for r in lab}
        if prev is not None:
            turn.append(1 - len(rules & prev[0]) / max(len(rules), len(prev[0])))
            turn_no_trend.append(1 - len(rules_nt & prev[1]) / max(len(rules_nt), len(prev[1])))
        prev = (rules, rules_nt)
        blk = S.iloc[first + s: first + e]
        preds[s:e] = mdl.predict(blk)
        Xb = (ml_matrix(blk) - mdl.mu) / mdl.sd
        deployed = a.predict(Xb)
        # wording-level description: same consequents, centres/widths replaced by the named terms
        p = a.get_params()
        a.centers_ = (q[lab, np.arange(q.shape[1])] - mdl.mu) / mdl.sd
        a.log_sigmas_ = np.log(np.tile(width / mdl.sd, (a.n_rules, 1)))
        described = a.predict(Xb)
        a.set_params(p)
        fid_true.append(deployed)
        fid_pred.append(described)
    t, d = np.concatenate(fid_true), np.concatenate(fid_pred)
    return {"n_updates": len(starts), "wording_turnover_mean": float(np.mean(turn)),
            "wording_turnover_excl_trend": float(np.mean(turn_no_trend)),
            "updates_with_any_change_%": float(np.mean(np.array(turn) > 0) * 100),
            "wording_description_vs_deployed_R2": r2(t, d)}, preds


# ------------------------------------------------------------------ 3/4.
def noninf_and_share(S, cfg, first, P):
    h, every = cfg["h"], cfg["every"]
    y = P["actual"].to_numpy()
    ni, share = {}, {}
    for b, f in BASES.items():
        e_new = P[f"ST-AFC + {b}"].to_numpy() - y
        e_ref = P[f"{b} (frozen)"].to_numpy() - y
        ni[b] = {"MAE_change_%": (np.abs(e_new).mean() / np.abs(e_ref).mean() - 1) * 100,
                 "noninferior_p_5pct": noninferiority_p(e_new, e_ref, h, 0.05)}
        bp, err, _, _ = base_stream(S, h, first, f, every)
        out = run_stafc(S, h, first, bp, err, every, cfg["k"])
        assert np.allclose(out["pred"], P[f"ST-AFC + {b}"].to_numpy())
        share[b] = grid_share(out)
    return ni, share


def grid_share(out):
    """Mean |grid-rule part| vs mean |baseline part| of the deployed correction."""
    H, m, Z = out["hist"], out["model"], out["Z"]
    corr = out["corr"]
    n, every = len(corr), max(1, round(len(corr) / len(H)))
    base = np.repeat(H["baseline"].to_numpy() / 100, every)[:n]
    grid = corr - base
    return {"mean_abs_baseline_pp": float(np.abs(base).mean() * 100),
            "mean_abs_grid_pp": float(np.abs(grid).mean() * 100),
            "grid_share_%": float(np.abs(grid).sum() / (np.abs(grid).sum() + np.abs(base).sum()) * 100)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, res = {}, {}
    for case, cfg in CASES.items():
        S = samples(cfg, cache)
        first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
        P = pd.read_csv(f"results/stafc/{case}/predictions.csv", index_col=0, parse_dates=True)
        PX = pd.read_csv(f"results/stafc/{case}/predictions_with_existing.csv", index_col=0, parse_dates=True)
        M = json.loads(Path(f"results/stafc/{case}/metrics.json").read_text())
        r = {"surrogate_GBM": surrogate(S, cfg, first, P)}
        assert abs(r["surrogate_GBM"]["once_pretest_R2"] - M["fidelity"]["posthoc_surrogate_of_frozen_GBM_R2"]) < 1e-6
        r["noninferiority_vs_frozen_base"], r["stafc_grid_share"] = noninf_and_share(S, cfg, first, P)
        for name, pso in (("ANFIS (refit)", False), ("PSO-ANFIS (refit)", True)):
            w, p = anfis_wording(S, cfg, first, pso)
            assert np.allclose(p, PX[name].to_numpy()), name  # same models as the comparison
            r[name] = w
            print(case, name, w)
        print(case, json.dumps(r["surrogate_GBM"]), json.dumps(r["noninferiority_vs_frozen_base"]))
        res[case] = r
        (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
