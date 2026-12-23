"""Tree surrogate (depth 3, sensitivity depth 5) for models without rules; see
results/stafc/explain_accuracy/TREE_SURROGATE_DESIGN.md.

    python scripts/run_tree_surrogate.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurofuzzy.baselines import LSTMModel, lightgbm_model  # noqa: E402
from neurofuzzy.monthly import SeasonalNaive, add_recent_error, r2  # noqa: E402
from run_adaptive_base_study import SEASON, base_streams  # noqa: E402
from run_existing_comparison import CASES, build  # noqa: E402
from run_rules_on_benchmarks import stream  # noqa: E402
from run_stafc_study import BASES, base_stream  # noqa: E402

OUT = Path("results/stafc/explain_accuracy")


def tree_refit(S, h, first, every, k, pred, depth):
    pos, y = S["pos"].to_numpy(), S["y"].to_numpy()
    Sx = add_recent_error(S, pd.Series(y / pred - 1, index=S.index), h, k=k)
    X = np.c_[Sx["season_temp"], Sx["temp_anom"], np.nan_to_num(Sx["recent_err"].to_numpy()), Sx["month"],
              np.nan_to_num(Sx["growth"].to_numpy()), Sx["y_last"] / Sx["y_same_month_ly"], Sx["trend"]]
    target = pred / SeasonalNaive().predict(S) - 1
    ok = ~np.isnan(target) & np.isfinite(X).all(axis=1)
    nxt = np.full(len(S) - first, np.nan)
    m = None
    for j, i in enumerate(range(first, len(S))):
        if j % every == 0:
            msk = (pos <= pos[i]) & ok
            m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=0).fit(X[msk], target[msk])
        if ok[i]:
            nxt[j] = m.predict(X[[i]])[0]
    t = target[first:]
    v = ~np.isnan(nxt) & ~np.isnan(t)
    return r2(t[v], nxt[v])


def main():
    cache, res = {}, {}
    for case in ("pjme_h3", "pjm_h13"):
        cfg = CASES[case]
        S, series, _ = build(case, cfg, cache)
        h, every, k, ds = cfg["h"], cfg["every"], cfg["k"], cfg["ds"]
        first = int(np.where(S.index >= pd.Timestamp(cfg["test"]))[0][0])
        P = pd.read_csv(f"results/stafc/adaptive_strong/{case}/predictions.csv", index_col=0, parse_dates=True)
        B = base_streams(S, h, first, every, series, SEASON[ds], "hw_" + ds, cache)
        gbm, _, _, _ = base_stream(S, h, first, BASES["GBM"], every)
        streams = {"Ridge (refit)": B["ridge"], "Holt-Winters (ETS)": B["HW"], "ridge+HW combo (no rules)": B["combo"],
                   "LightGBM (refit)": stream(S, h, first, every, lightgbm_model, False, P["LightGBM (refit)"]),
                   "LSTM (refit)": stream(S, h, first, every, lambda: LSTMModel(cfg["L"]), True, P["LSTM (refit)"]),
                   "GBM (frozen)": gbm}
        res[case] = {}
        for n, s in streams.items():
            res[case][n] = {"tree_depth3_R2": tree_refit(S, h, first, every, k, s, 3),
                            "tree_depth5_R2": tree_refit(S, h, first, every, k, s, 5)}
            print(case, f"{n:<28s}", {a: round(b, 3) for a, b in res[case][n].items()})
        (OUT / "tree_surrogate.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
