"""Accuracy vs explanation fidelity (Pareto view), paper/figures/fig_explain_accuracy.png."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_paper_figures import AQUA, BLUE, GRID, INK, INK2, ORANGE  # noqa: E402,F401

FLOOR = -1.0
SHORT = {"Ridge (refit)": "Ridge", "Holt-Winters (ETS)": "Holt-Winters", "ridge+HW combo (no rules)": "Ridge+HW avg.",
         "LightGBM (refit)": "LightGBM", "LSTM (refit)": "LSTM", "GBM (frozen)": "GBM (frozen)",
         "ANFIS (refit)": "ANFIS", "PSO-ANFIS (refit)": "PSO-ANFIS", "ST-AFC + ridge": "ST-AFC (frozen ridge)",
         "ST-AFC + Holt-Winters": "ST-AFC (adaptive, HW)", "ST-AFC + ridge+HW combo": "ST-AFC (adaptive, avg.)", "eTS (evolving)": "eTS",
         "ANFIS (fixed premises)": "ANFIS (fixed premises)"}
OFF = {  # label offsets (points) to avoid collisions
    ("pjme_h3", "ST-AFC + ridge+HW combo"): (-6, -12, "left"), ("pjme_h3", "ST-AFC + ridge"): (5, 4, "left"),
    ("pjme_h3", "ridge+HW combo (no rules)"): (-5, 4, "right"), ("pjme_h3", "Ridge (refit)"): (-5, -3, "right"),
    ("pjme_h3", "Holt-Winters (ETS)"): (5, 2, "left"), ("pjme_h3", "ANFIS (refit)"): (5, -9, "left"),
    ("pjm_h13", "ridge+HW combo (no rules)"): (14, -55, "left"), ("pjm_h13", "Holt-Winters (ETS)"): (30, -28, "left"),
    ("pjm_h13", "Ridge (refit)"): (6, -4, "left"), ("pjm_h13", "ST-AFC + Holt-Winters"): (-4, -13, "left"),
    ("pjm_h13", "ST-AFC + ridge"): (5, 4, "left"), ("pjm_h13", "PSO-ANFIS (refit)"): (-2, 34, "right"),
    ("pjm_h13", "ANFIS (fixed premises)"): (-6, 2, "right"), ("pjme_h3", "ANFIS (fixed premises)"): (-5, 3, "right"),
}
TITLE = {"pjme_h3": "PJM East, 3 months ahead", "pjm_h13": "PJM RTO, 13 weeks ahead"}


def group(n):
    if n.startswith("ST-AFC"):
        return "ST-AFC: own rule table", BLUE, "o"
    if "ANFIS" in n or n.startswith("eTS"):
        return "Neuro-fuzzy: own rules read as worded", ORANGE, "^"
    return "No rules: best post-hoc summary (rule grid or tree)", AQUA, "s"


def main():
    R = json.loads(Path("results/stafc/explain_accuracy/results.json").read_text())
    # models without rules: use the better of the rule-grid and the depth-3 tree surrogate
    T = json.loads(Path("results/stafc/explain_accuracy/tree_surrogate.json").read_text())
    for case, tr in T.items():
        for n, v in tr.items():
            m = R[case]["models"][n]
            m["grid_surrogate_R2"], m["tree3_surrogate_R2"] = m["explanation_R2"], v["tree_depth3_R2"]
            m["explanation_R2"] = max(m["explanation_R2"], v["tree_depth3_R2"])
    # eTS (20th benchmark): its rules read as worded, as for ANFIS
    E = json.loads(Path("results/stafc/ets_benchmark/results.json").read_text())
    for case, e in E.items():
        M = R[case]["models"]
        best = min(e["test_MAE"], e["best_existing_MAE"])
        M["eTS (evolving)"] = {"MAE": e["test_MAE"], "MAE_above_best_%": (e["test_MAE"] / best - 1) * 100,
                               "explanation_R2": e["wording_fidelity_R2"], "wording_turnover": e["wording_turnover_mean"]}
    # ANFIS with fixed premises (closest fixed-rule benchmark): rules read as worded
    F = json.loads(Path("results/stafc/fixed_premise/results.json").read_text())
    for case, f in F.items():
        M = R[case]["models"]
        best = min(min(v["MAE"] for v in M.values()), f["MAE"])
        M["ANFIS (fixed premises)"] = {"MAE": f["MAE"], "MAE_above_best_%": (f["MAE"] / best - 1) * 100,
                                       "explanation_R2": f["wording"]["wording_description_vs_deployed_R2"]}
    Path("results/stafc/explain_accuracy/results_with_tree.json").write_text(json.dumps(R, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    for ax, (case, r) in zip(axes, R.items()):
        M = r["models"]
        ax.axhspan(FLOOR - 0.25, 0, color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.text(0.02, -0.42 if case == "pjme_h3" else -0.86, "explanation worse than none (R² < 0)", transform=ax.get_yaxis_transform(),
                ha="left", va="top", fontsize=5.6, color=INK2, style="italic")
        pts = sorted(((v["MAE_above_best_%"], max(v["explanation_R2"], FLOOR), n) for n, v in M.items()))
        front, best_y = [], -9
        for x, y, n in pts:
            if y > best_y:
                front.append((x, y)), None
                best_y = y
        fx = [p[0] for p in front]
        fy = [p[1] for p in front]
        ax.step(fx + [max(p[0] for p in pts) * 1.05], fy + [fy[-1]], where="post", color=INK2, lw=0.8, ls="--", zorder=1)
        for x, y, n in pts:
            lab, col, mk = group(n)
            clipped = M[n]["explanation_R2"] < FLOOR
            ax.scatter(x, y, s=34, marker="v" if clipped else mk, color=col, edgecolor="white", lw=0.8, zorder=3, label=lab)
            txt = SHORT.get(n, n) + (f"\n(R² = {M[n]['explanation_R2']:.1f})" if clipped else "")
            dx, dy, ha = OFF.get((case, n), (4, 3, "left"))
            ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.4, color=INK, ha=ha,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5) if abs(dy) > 20 else None)
        ax.set_title(TITLE[case], fontsize=7.5, color=INK)
        ax.set_xlabel("MAE above the best model (%)  ← more accurate")
        ax.set_ylim(FLOOR - 0.15, 1.12)
        ax.set_xlim(left=-2)
    axes[0].set_ylabel("Fidelity of published explanation (R²)  ↑")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="", marker=m, color=c, markersize=5) for c, m in ((BLUE, "o"), (ORANGE, "^"), (AQUA, "s"))]
    hs.append(Line2D([], [], color=INK2, ls="--", lw=0.8))
    labs = ["ST-AFC: own rule table", "Neuro-fuzzy: own rules read as worded",
            "No rules: best post-hoc summary (rule grid or tree)", "Pareto front (▼ = below axis)"]
    fig.legend(hs, labs, loc="lower center", ncol=4, fontsize=6, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = Path("paper/figures/fig_explain_accuracy.png")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
