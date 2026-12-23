"""eTS (evolving Takagi-Sugeno) as the 20th benchmark.

Design fixed in results/stafc/ets_benchmark/PREREGISTRATION.md before running.

    python scripts/run_ets_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy.ets import ETS  # noqa: E402
from neurofuzzy.monthly import diebold_mariano, ml_matrix, r2  # noqa: E402
from run_adaptive_base_study import VAL_START  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402

RUN = ("pjme_h3", "pjm_h13")
RADII = (0.2, 0.3, 0.4, 0.5, 0.7)
OUT = Path("results/stafc/ets_benchmark")


def run_ets(S, h, start, every, r, q=None, width=None):
    """Stream known samples into eTS; forecast each block from `start` on. Optionally track wording."""
    pos = S["pos"].to_numpy()
    X, ly = ml_matrix(S), S["y_same_month_ly"].to_numpy()
    R = S["y"].to_numpy() / ly
    known0 = pos + h <= pos[start]
    m = ETS(r=r).set_scaling(X[known0], R[known0])
    seen = np.zeros(len(S), bool)
    n = len(S) - start
    starts = list(range(0, n, every))
    pred, nrules, turn, prev, dep, desc, upd_ms = np.empty(n), [], [], None, [], [], []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        i = start + s
        new = np.where((pos + h <= pos[i]) & ~seen)[0]
        t0 = time.perf_counter()
        m.partial_fit(X[new], R[new])
        upd_ms.append((time.perf_counter() - t0) * 1e3)
        seen[new] = True
        blk = slice(start + s, start + e)
        pred[s:e] = m.predict(X[blk]) * ly[blk]
        nrules.append(m.n_rules)
        if q is not None:
            lab = np.abs(m.centers_x_original()[:, None, :] - q[None]).argmin(axis=1)
            rules = {tuple(x) for x in lab}
            if prev is not None:
                turn.append(1 - len(rules & prev) / max(len(rules), len(prev)))
            prev = rules
            xs = m._sx(X[blk])
            cs = (q[lab, np.arange(q.shape[1])] - m.xlo) / m.xsp  # named terms, scaled
            ws = width / m.xsp
            lw = -0.5 * (((xs[:, None, :] - cs[None]) / ws) ** 2).sum(-1)
            lw -= lw.max(1, keepdims=True)
            lam = np.exp(lw); lam /= lam.sum(1, keepdims=True)
            dep.append(m.predict_scaled(X[blk]))
            desc.append(m.predict_scaled(X[blk], lam=lam))
    out = {"pred": pred, "n_rules": nrules, "update_ms": float(np.mean(upd_ms))}
    if q is not None:
        out.update(turnover=np.array(turn), fidelity=r2(np.concatenate(dep), np.concatenate(desc)))
    return out


def run_case(case, cfg, cache):
    S, _, _ = build(case, cfg, cache)
    h, every, ds = cfg["h"], cfg["every"], cfg["ds"]
    pos, y = S["pos"].to_numpy(), S["y"].to_numpy()
    first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
    fv = int(np.where(S.index >= pd.Timestamp(VAL_START[ds]))[0][0])
    val = {}
    for r in RADII:
        o = run_ets(S, h, fv, every, r)
        val[r] = float(np.mean(np.abs(y[fv:first] - o["pred"][: first - fv])))
    rsel = min(val, key=val.get)
    Xref = ml_matrix(S[pos + h <= pos[first]])
    q = np.quantile(Xref, [1 / 6, 0.5, 5 / 6], axis=0)
    width = np.maximum((q[2] - q[0]) / 4, 1e-6)
    o = run_ets(S, h, first, every, rsel, q, width)
    yt = y[first:]
    P = pd.read_csv(f"results/stafc/adaptive/{case}/predictions.csv", index_col=0)
    assert np.allclose(P["actual"].to_numpy(), yt)
    mae = {c: float(np.mean(np.abs(P[c].to_numpy() - yt))) for c in P.columns if c != "actual"}
    e = o["pred"] - yt
    m_ets = float(np.abs(e).mean())
    best = min(mae, key=mae.get)
    sel = json.loads(Path(f"results/stafc/adaptive/{case}/results.json").read_text())["selected"]
    ranked = sorted(list(mae.values()) + [m_ets])
    pd.DataFrame({"actual": yt, "eTS (evolving)": o["pred"]}, index=P.index).to_csv(OUT / f"predictions_{case}.csv")
    return {
        "val_MAE_by_radius": {str(k): v for k, v in val.items()}, "selected_radius": rsel,
        "test_MAE": m_ets, "rank_among_all": ranked.index(m_ets) + 1, "n_models_ranked": len(ranked),
        "best_existing": best, "best_existing_MAE": mae[best],
        "pct_above_best": (m_ets / min(m_ets, mae[best]) - 1) * 100 if m_ets > mae[best] else 0.0,
        "pct_vs_best_existing": (m_ets / mae[best] - 1) * 100,
        "vs_ANFIS_refit_%": (m_ets / mae["ANFIS (refit)"] - 1) * 100,
        "DM_p_vs_STAFC_frozen_ridge": diebold_mariano(e, P["ST-AFC + ridge"].to_numpy() - yt, h),
        "DM_p_vs_STAFC_adaptive": diebold_mariano(e, P[sel].to_numpy() - yt, h),
        "STAFC_adaptive": sel, "STAFC_adaptive_MAE": mae[sel], "STAFC_frozen_ridge_MAE": mae["ST-AFC + ridge"],
        "rules": {"first": o["n_rules"][0], "last": o["n_rules"][-1], "min": int(min(o["n_rules"])), "max": int(max(o["n_rules"]))},
        "wording_turnover_mean": float(o["turnover"].mean()),
        "updates_with_any_change_%": float((o["turnover"] > 0).mean() * 100),
        "wording_fidelity_R2": o["fidelity"], "n_updates": len(o["n_rules"]), "update_ms": o["update_ms"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, res = {}, {}
    for case in RUN:
        res[case] = run_case(case, CASES[case], cache)
        (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
        print(case, json.dumps(res[case], indent=1, default=float))


if __name__ == "__main__":
    main()
