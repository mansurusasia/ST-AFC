"""ST-AFC study: frozen base forecasters + fixed-wording fuzzy correction, monthly updates.

Cases
  pjme_h1, pjme_h3      PJM East monthly mean load, 1- and 3-month ahead, test 2013-01..2018-07
                        (+ the same with a synthetic -8 % step from 2015-07)
  pjm_h4, pjm_h13       PJM RTO weekly mean load (EIA-930), 4- and 13-week ahead,
                        test 2020-01..2026-11 (COVID-2020 and the 2024-26 growth surge)

Protocol
  * each base model (ridge, gradient boosting, MLP) is trained once on data known
    at the first test origin, then frozen (O1 measures what that costs);
  * before the test period, an expanding-window refit of the same base gives
    honest out-of-sample errors to initialise the correction (warm-up);
  * ST-AFC's membership functions / rule text are fixed at the first test origin;
    the 28 rule percentages are re-estimated every month (every 4 weeks for weekly).

    python scripts/run_stafc_study.py              # all cases
    python scripts/run_stafc_study.py --cases pjme_h1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy import load_eia_pjm, load_pjme  # noqa: E402
from neurofuzzy.monthly import (  # noqa: E402
    RidgeBase, SeasonalNaive, add_recent_error, aggregate, build_samples, diebold_mariano,
    fit_at_origin, gbm, mlp, oos_base_residuals, r2, rolling_forecast, to_monthly,
)
from neurofuzzy.stafc import INPUTS, STAFC  # noqa: E402
from run_real_shift_study import WINDOWS  # noqa: E402

BASES = {"ridge": RidgeBase, "GBM": gbm, "MLP": mlp}
REFIT_RIDGE = "Ridge (refit)"


def base_stream(S, h, first, factory, every, min_train=36):
    """Warm-up OOS base forecasts before the test, frozen-base forecasts after."""
    pos, y = S["pos"].to_numpy(), S["y"].to_numpy()
    pred = np.full(len(S), np.nan)
    fitted, last = None, None
    for i in range(first):
        t = pos[i]
        known = pos + h <= t
        if known.sum() < min_train:
            continue
        if fitted is None or t - last >= every:
            fitted, last = factory().fit(S[known]), t
        pred[i] = fitted.predict(S.iloc[[i]])[0]
    t0 = time.perf_counter()
    frozen = factory().fit(S[pos + h <= pos[first]])
    fit_ms = (time.perf_counter() - t0) * 1e3
    pred[first:] = frozen.predict(S.iloc[first:])
    return pred, y / pred - 1, frozen, fit_ms


def run_stafc(S, h, first, base_pred, err, every, k_recent, recent=None, model_cls=STAFC, **stafc_kw):
    """`recent` optionally replaces the recent-error input (e.g. a short-horizon error)."""
    pos = S["pos"].to_numpy()
    Sx = add_recent_error(S, pd.Series(err, index=S.index), h, k=k_recent)
    if recent is not None:
        Sx["recent_err"] = recent
    Z = Sx[list(INPUTS)].to_numpy().copy()
    has_recent = ~np.isnan(Z[:, 2])
    Z[:, 2] = np.nan_to_num(Z[:, 2], nan=0.0)
    usable = ~np.isnan(err) & has_recent
    m = model_cls(**stafc_kw).define_terms(Z[(pos + h <= pos[first]) & usable])
    wording0 = m.rule_texts()

    test = np.arange(first, len(S))
    corr, table, top2, hist, hist_dates, upd_ms, pred_ms = [], [], [], [], [], [], []
    for k, i in enumerate(test):
        if k % every == 0:
            mask = (pos + h <= pos[i]) & usable
            t0 = time.perf_counter()
            m.update(Z[mask], err[mask], pos[mask])
            upd_ms.append((time.perf_counter() - t0) * 1e3)
            hist.append(m.percentages())
            hist_dates.append(S["origin"].iloc[i])
        t0 = time.perf_counter()
        corr.append(m.correction(Z[[i]])[0])
        pred_ms.append((time.perf_counter() - t0) * 1e3)
        table.append(m.correction_from_table(Z[[i]])[0])
        top2.append(m.explain_top(Z[[i]], 2)[0])
    assert m.rule_texts() == wording0  # wording never changes
    corr, table, top2 = map(np.asarray, (corr, table, top2))
    return {
        "pred": base_pred[test] * (1 + corr), "corr": corr, "table": table, "top2": top2,
        "model": m, "Z": Z, "hist": pd.DataFrame(hist, index=pd.DatetimeIndex(hist_dates),
                                                   columns=["baseline"] + [f"R{j}" for j in range(1, m.n_rules)]),
        "update_ms": float(np.mean(upd_ms)), "predict_ms": float(np.mean(pred_ms)),
    }


def stability(hist: pd.DataFrame) -> dict:
    H = hist.to_numpy()
    d = np.abs(np.diff(H, axis=0))
    rules = H[:, 1:]
    big = (np.abs(rules[1:]) >= 0.1) & (np.abs(rules[:-1]) >= 0.1)
    flips = (np.sign(rules[1:]) != np.sign(rules[:-1])) & big
    return {
        "n_rules": H.shape[1], "n_updates": H.shape[0], "wording_changes": 0,
        "mean_abs_change_pp": float(d[:, 1:].mean()), "max_abs_change_pp": float(d[:, 1:].max()),
        "baseline_mean_abs_change_pp": float(d[:, 0].mean()),
        "sign_flip_rate": float(flips.sum() / max(big.sum(), 1)),
        "spearman_first_vs_last": float(spearmanr(H[0, 1:], H[-1, 1:]).statistic),
    }


def reclustered_turnover(S, h, first, every) -> float:
    """Wording turnover of the earlier re-clustered linguistic rules at the same update origins."""
    resid = oos_base_residuals(S, h)
    origins = S["origin"].iloc[first::every]
    prev, turn = None, []
    for o in origins:
        lab = {tuple(x) for x in fit_at_origin(S, h, resid, o).fz.term_labels_}
        if prev is not None:
            turn.append(1 - len(lab & prev) / max(len(lab), len(prev)))
        prev = lab
    return float(np.mean(turn))


def mae(a, b, mask=None):
    e = np.abs(np.asarray(a) - np.asarray(b))
    return float(np.nanmean(e if mask is None else e[mask]))


def run_case(name, S, h, test_start, every, k_recent, windows_fn, extra_shift_S=None):
    pos = S["pos"].to_numpy()
    first = int(np.where(S.index >= pd.Timestamp(test_start))[0][0])
    idx = S.index[first:]
    y = S["y"].to_numpy()[first:]
    print(f"\n=== {name}: {len(S)} samples, {len(idx)} test, update every {every} ===")

    P = pd.DataFrame({"actual": y}, index=idx)
    stable_mae, lat, stafc_out, frozen_models = {}, {}, {}, {}
    naive = SeasonalNaive().predict(S)
    P["Seasonal naive"] = naive[first:]
    pre = np.arange(first)
    stable_mae["Seasonal naive"] = mae(S["y"].to_numpy()[pre[-36:]], naive[pre[-36:]])

    for bname, factory in BASES.items():
        bp, err, frozen, fit_ms = base_stream(S, h, first, factory, every)
        frozen_models[bname] = (frozen, bp)
        P[f"{bname} (frozen)"] = bp[first:]
        ok = ~np.isnan(bp[:first])
        stable_mae[f"{bname} (frozen)"] = mae(S["y"].to_numpy()[:first][ok][-36:], bp[:first][ok][-36:])
        out = run_stafc(S, h, first, bp, err, every, k_recent)
        stafc_out[bname] = out
        P[f"ST-AFC + {bname}"] = out["pred"]
        lat[bname] = {"base_fit_once_ms": fit_ms, "stafc_update_ms": out["update_ms"],
                      "stafc_predict_ms": out["predict_ms"]}
        print(f"  {bname:<6s} frozen MAE {mae(y, bp[first:]):8.0f}   ST-AFC MAE {mae(y, out['pred']):8.0f}")

    Pr, _, _ = rolling_forecast(S, h, test_start, refit=True, refit_every=every,
                                only=["Ridge (statistical)"])
    P[REFIT_RIDGE] = Pr["Ridge (statistical)"].to_numpy()
    cols = [c for c in P.columns if c != "actual"]

    # ---------------- accuracy
    acc = {}
    for c in cols:
        e = P[c] - P["actual"]
        acc[c] = {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e**2).mean())),
                  "MAPE_%": float((e.abs() / P["actual"]).mean() * 100)}
    for b in BASES:
        ea = (P[f"ST-AFC + {b}"] - P["actual"]).to_numpy()
        acc[f"ST-AFC + {b}"]["DM_p_vs_frozen_base"] = diebold_mariano(ea, (P[f"{b} (frozen)"] - P["actual"]).to_numpy(), h)
        acc[f"ST-AFC + {b}"]["DM_p_vs_refit_ridge"] = diebold_mariano(ea, (P[REFIT_RIDGE] - P["actual"]).to_numpy(), h)

    # ---------------- O1: accuracy under change
    wins = windows_fn(S, P)
    by_window = {w: {c: mae(P["actual"], P[c], m) for c in cols} for w, m in wins.items()}
    loss = {c: {w: by_window[w][c] / stable_mae[c] - 1 for w in wins}
            for c in stable_mae}
    shift = None
    if extra_shift_S is not None:
        shift = run_case_shift(extra_shift_S, h, test_start, every, k_recent)

    # ---------------- O3: fidelity and stability
    fid, stab = {}, {}
    for b, out in stafc_out.items():
        fid[b] = {
            "table_vs_deployed_R2": r2(out["corr"], out["table"]),
            "table_vs_deployed_max_abs_pp": float(np.max(np.abs(out["corr"] - out["table"])) * 100),
            "top2_rules_vs_deployed_R2": r2(out["corr"], out["top2"]),
            "top2_rules_vs_deployed_MAE_pp": float(np.mean(np.abs(out["corr"] - out["top2"])) * 100),
        }
        stab[b] = stability(out["hist"])
    # post-hoc reference: same 28-rule grid fitted after the fact to mimic the frozen GBM
    gbm_frozen, gbm_bp = frozen_models["GBM"]
    Zg = stafc_out["GBM"]["Z"]
    target = gbm_bp / naive - 1
    tr = (pos + h <= pos[first]) & ~np.isnan(target)
    sur = STAFC().define_terms(Zg[tr]).update(Zg[tr], target[tr])
    fid["posthoc_surrogate_of_frozen_GBM_R2"] = r2(target[first:], sur.correction(Zg[first:]))
    stab["reclustered_rules_wording_turnover"] = reclustered_turnover(S, h, first, every)

    res = {"case": name, "h": h, "n_test": len(P), "update_every": every, "accuracy": acc,
           "stable_period_MAE": stable_mae, "mae_by_window": by_window, "loss_vs_stable": loss,
           "synthetic_step_shift": shift, "fidelity": fid, "stability": stab, "latency": lat}
    return res, P, stafc_out


def run_case_shift(S, h, test_start, every, k_recent):
    """PJME only: same protocol on the series with a -8 % step from 2015-07."""
    first = int(np.where(S.index >= pd.Timestamp(test_start))[0][0])
    y = S["y"].to_numpy()
    win = (S.index >= "2015-07-01") & (S.index < "2016-07-01")
    out = {}
    for b, f in BASES.items():
        bp, err, _, _ = base_stream(S, h, first, f, every)
        st = run_stafc(S, h, first, bp, err, every, k_recent)
        w = win[first:]
        out[f"{b} (frozen)"] = mae(y[first:], bp[first:], w)
        out[f"ST-AFC + {b}"] = mae(y[first:], st["pred"], w)
    Pr, _, _ = rolling_forecast(S, h, test_start, refit=True, refit_every=every, only=["Ridge (statistical)"])
    out[REFIT_RIDGE] = mae(Pr["actual"], Pr["Ridge (statistical)"], win[first:])
    return out


def pjme_windows(S, P):
    anom = S.loc[P.index, "target_anom"].abs()
    ext = (anom >= anom.quantile(0.75)).to_numpy()
    return {"whole test": np.ones(len(P), bool), "normal weather": ~ext, "extreme weather": ext}


def pjm_windows(S, P):
    w = {"whole test": np.ones(len(P), bool)}
    for k, (a, b) in WINDOWS.items():
        w[k] = ((P.index >= pd.Timestamp(a)) & (P.index < pd.Timestamp(b)))
    return w


def write_case(res, P, stafc_out, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    P.to_csv(out_dir / "predictions.csv")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    for b, o in stafc_out.items():
        o["hist"].to_csv(out_dir / f"rule_percentages_{b}.csv")
    m = stafc_out["ridge"]["model"]
    Zr = stafc_out["ridge"]["Z"][-12:]
    (out_dir / "rule_table_ridge.txt").write_text(
        "All 28 rules (ST-AFC + ridge, last update):\n" + "\n".join(m.rule_table()) +
        "\n\nMost active over the last 12 test periods:\n" + "\n".join(m.rule_table(Zr, top=5)) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        H = stafc_out["ridge"]["hist"]
        keep = ["baseline"] + list(H.iloc[:, 1:].abs().mean().sort_values(ascending=False).index[:5])
        texts = dict(zip(H.columns, m.rule_texts()))
        fig, axes = plt.subplots(2, 1, figsize=(11, 7))
        for c in keep:
            axes[0].step(H.index, H[c], where="post", label=texts[c][:90], lw=1.3)
        axes[0].axhline(0, color="k", lw=0.5)
        axes[0].set_ylabel("rule value (%)")
        axes[0].set_title(f"{res['case']}: ST-AFC + ridge rule percentages per update (wording fixed)")
        axes[0].legend(fontsize=6.5)
        axes[1].plot(P.index, P["actual"], "k", lw=1.8, label="actual")
        for c in ["ridge (frozen)", "ST-AFC + ridge", "GBM (frozen)", REFIT_RIDGE]:
            axes[1].plot(P.index, P[c], lw=1, label=c)
        axes[1].legend(fontsize=8, ncol=3)
        axes[1].set_ylabel("load (MW)")
        fig.tight_layout()
        fig.savefig(out_dir / "stafc.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)


def md_case(res) -> str:
    acc, cols = res["accuracy"], list(res["accuracy"])
    L = [f"## {res['case']} (h = {res['h']}, {res['n_test']} test periods, update every {res['update_every']})\n",
         "| Model | MAE | RMSE | MAPE % | DM p vs frozen base | DM p vs refit ridge |", "|---|---|---|---|---|---|"]
    for c in cols:
        a = acc[c]
        L.append(f"| {c} | {a['MAE']:.0f} | {a['RMSE']:.0f} | {a['MAPE_%']:.2f} | "
                 f"{a.get('DM_p_vs_frozen_base', float('nan')):.3f} | {a.get('DM_p_vs_refit_ridge', float('nan')):.3f} |")
    wins = list(res["mae_by_window"])
    L += ["\n**MAE by period**\n", "| Model | " + " | ".join(wins) + " |", "|---|" + "---|" * len(wins)]
    for c in cols:
        L.append(f"| {c} | " + " | ".join(f"{res['mae_by_window'][w][c]:.0f}" for w in wins) + " |")
    L += ["\n**O1: error increase vs the model's own stable pre-test period**\n",
          "| Model | stable MAE | " + " | ".join(wins) + " |", "|---|---|" + "---|" * len(wins)]
    for c, d in res["loss_vs_stable"].items():
        L.append(f"| {c} | {res['stable_period_MAE'][c]:.0f} | " + " | ".join(f"{d[w] * 100:+.0f}%" for w in wins) + " |")
    if res["synthetic_step_shift"]:
        L += ["\n**Synthetic −8 % step from 2015-07, MAE over the next 12 months**\n",
              "| Model | MAE |", "|---|---|"] + [f"| {k} | {v:.0f} |" for k, v in res["synthetic_step_shift"].items()]
    L += ["\n**O3: fidelity**\n```json\n" + json.dumps(res["fidelity"], indent=2) + "\n```",
          "\n**O3: stability**\n```json\n" + json.dumps(res["stability"], indent=2) + "\n```",
          "\n**Latency (ms)**\n```json\n" + json.dumps(res["latency"], indent=2) + "\n```\n"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["pjme_h1", "pjme_h3", "pjm_h4", "pjm_h13"])
    ap.add_argument("--out", default="results/stafc")
    args = ap.parse_args()
    out = Path(args.out)
    md = ["# ST-AFC study results\n"]
    pjme = pjm = None
    for case in args.cases:
        ds, hs = case.split("_h")
        h = int(hs)
        if ds == "pjme":
            pjme = pjme if pjme is not None else load_pjme("data")
            m = to_monthly(pjme)
            S = build_samples(m, h, clim_end="2012-12-31")
            sh = pjme.copy()
            sh.loc["2015-07-01":, "load"] *= 0.92
            S_sh = build_samples(to_monthly(sh), h, clim_end="2012-12-31")
            res, P, so = run_case(case, S, h, "2013-01-01", every=1, k_recent=3,
                                  windows_fn=pjme_windows, extra_shift_S=S_sh)
        else:
            pjm = pjm if pjm is not None else load_eia_pjm("data")
            w = aggregate(pjm, "W")
            S = build_samples(w, h, clim_end="2019-12-31", freq="W")
            res, P, so = run_case(case, S, h, "2020-01-01", every=4, k_recent=4, windows_fn=pjm_windows)
        write_case(res, P, so, out / case)
        md.append(md_case(res))
        (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
