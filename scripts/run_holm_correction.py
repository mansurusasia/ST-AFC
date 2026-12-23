"""Holm correction of the Diebold-Mariano tests reported in the paper.

Families (one per case):
  F1  ST-AFC against its own frozen base (ridge, GBM, MLP), both cases together (6 tests)
  F2  ST-AFC on the frozen ridge against every other model of the case (24 tests)
  F3  validation-selected ST-AFC on its adaptive base against every other model (24 tests)
  F4  rule-free ridge/HW combination against every other model (24 tests)

Holm's step-down method controls the family-wise error rate at 5 % within each family.
Inputs are the saved forecasts of the earlier runs plus the fixed-premise ANFIS benchmark.

    python scripts/run_holm_correction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurofuzzy.monthly import diebold_mariano  # noqa: E402

H = {"pjme_h3": 3, "pjm_h13": 13}
SELECTED = {"pjme_h3": "ST-AFC + ridge+HW combo", "pjm_h13": "ST-AFC + Holt-Winters"}
COMBO = "ridge+HW combo (no rules)"
OUT = Path("results/stafc/holm")


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, run, adj = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


def forecasts(case):
    P = pd.read_csv(f"results/stafc/adaptive/{case}/predictions.csv", index_col=0, parse_dates=True)
    E = pd.read_csv(f"results/stafc/ets_benchmark/predictions_{case}.csv", index_col=0, parse_dates=True)
    F = pd.read_csv(f"results/stafc/fixed_premise/predictions_{case}.csv", index_col=0, parse_dates=True)
    assert P.index.equals(E.index) and P.index.equals(F.index)
    P["eTS (evolving)"] = E["eTS (evolving)"]
    P["ANFIS (fixed premises)"] = F["ANFIS (fixed premises)"]
    return P


def family_vs_all(P, ref, h):
    y = P["actual"].to_numpy()
    er = P[ref].to_numpy() - y
    raw = {c: diebold_mariano(er, P[c].to_numpy() - y, h) for c in P.columns if c not in ("actual", ref)}
    adj = holm(raw)
    return {c: {"MAE_ref": float(np.abs(er).mean()), "MAE_other": float(np.abs(P[c] - P["actual"]).mean()),
                "p_raw": raw[c], "p_holm": adj[c]} for c in sorted(raw, key=raw.get)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, f1 = {}, {}
    for case, h in H.items():
        P = forecasts(case)
        y = P["actual"].to_numpy()
        for b in ("ridge", "GBM", "MLP"):
            f1[f"{case}: ST-AFC + {b} vs {b} (frozen)"] = diebold_mariano(
                P[f"ST-AFC + {b}"].to_numpy() - y, P[f"{b} (frozen)"].to_numpy() - y, h)
        res[case] = {"n_models": len(P.columns) - 1,
                     "F2_STAFC_frozen_ridge": family_vs_all(P, "ST-AFC + ridge", h),
                     "F3_STAFC_selected": family_vs_all(P, SELECTED[case], h),
                     "F4_combination": family_vs_all(P, COMBO, h)}
    a1 = holm(f1)
    res["F1_STAFC_vs_own_frozen_base"] = {k: {"p_raw": f1[k], "p_holm": a1[k]} for k in sorted(f1, key=f1.get)}
    (OUT / "results.json").write_text(json.dumps(res, indent=2))

    print("F1", json.dumps(res["F1_STAFC_vs_own_frozen_base"], indent=1))
    for case in H:
        for fam in ("F2_STAFC_frozen_ridge", "F3_STAFC_selected", "F4_combination"):
            print(f"\n{case} {fam} (n models {res[case]['n_models']})")
            for c, d in res[case][fam].items():
                if d["p_raw"] < 0.1:
                    print(f"  {c:<36s} MAE {d['MAE_ref']:7.0f} vs {d['MAE_other']:7.0f}  p {d['p_raw']:.4f}  holm {d['p_holm']:.4f}")


if __name__ == "__main__":
    main()
