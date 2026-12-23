"""Figures for the ST-AFC paper (paper/figures/*.png, 300 dpi, print-friendly).

Colours: first three categorical slots of the reference palette (validated all-pairs),
always paired with a second encoding (line style / marker / hatch) for greyscale print.

    python scripts/make_paper_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neurofuzzy import load_eia_pjm  # noqa: E402
from neurofuzzy.monthly import aggregate  # noqa: E402
from run_real_shift_study import WINDOWS  # noqa: E402

OUT = Path("paper/figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL = 3.5  # IEEE single-column width, inches
WIN_SHORT = {"pre-COVID 2020": "pre-COVID", "COVID shock": "COVID\nshock", "recovery": "recovery",
             "normalisation": "normalisation", "growth surge": "growth surge"}


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 3.3))
    ax.set_xlim(0, 100), ax.set_ylim(0, 50), ax.axis("off")

    def box(x, y, w, h, title, body, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc="white", ec=INK, lw=0.9, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=6.6, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=5.5, color=INK, linespacing=1.35)

    def arrow(a, b, text=None, off=(0, 1.0), ha="center"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK,
                                     shrinkA=0, shrinkB=0))
        if text:
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha=ha,
                    fontsize=5.4, color=INK2, linespacing=1.2)

    W = 19.5
    X = [0.5, 27, 53.5, 80]
    box(X[0], 33, W, 16, "Base inputs (origin t)", "calendar month,\ndemand same month\nlast year, latest demand,\ntrend, temp. anomaly")
    box(X[1], 33, W, 16, "1  Base forecaster", "ridge / GBM / MLP;\nfrozen after training\n(adaptive setting:\nretrained each update)")
    box(X[2], 33, W, 16, "Forecast", "$\\hat{y}_{t+h} = b_{t+h}\\,(1 + c)$")
    box(X[0], 9, W, 18, "Correction inputs z", "season: normal temp.\nof the target month;\ntemperature anomaly;\nrecent base error\n(mean of last k known e)")
    box(X[1], 9, W, 18, "2  Fuzzy correction", "3 inputs x 3 fixed terms,\n27-rule grid\n+ baseline rule R0;\n$c = c_0 + \\Sigma_r\\, \\bar{w}_r c_r$")
    box(X[2], 9, W, 18, "3  Periodic update", "every month / 4 weeks:\nre-estimate only the 28\npercentages $c_0, ..., c_{27}$\n(penalised least squares)", dashed=True)
    box(X[3], 28, W, 18, "Explanation", "rule table: fixed text\n+ current % (0.1 %);\nfor each forecast:\nbaseline + top-2 rules")
    box(X[3], 2, W, 16, "Observed demand y", "relative base errors\n$e = y/b - 1$ for\ntargets already observed")

    arrow((X[0] + W + 0.7, 41), (X[1] - 0.7, 41))
    arrow((X[1] + W + 0.7, 41), (X[2] - 0.7, 41), "base $b$")
    arrow((X[0] + W + 0.7, 18), (X[1] - 0.7, 18))
    arrow((X[1] + W + 0.7, 24), (X[2] - 0.7, 34.5), "correction $c$", off=(-1.2, 0.8), ha="right")
    arrow((X[2] - 0.7, 12), (X[1] + W + 0.7, 12), "new\nrule %", off=(0, 0.8))
    arrow((X[3] - 0.7, 10), (X[2] + W + 0.7, 13), "errors $e$", off=(0, -3.2))
    arrow((X[2] + W + 0.7, 22), (X[3] - 0.7, 33))
    ax.text(50, 0.3, "Fixed wording: the terms, rule text and membership functions are set once at the first test origin and never change.",
            ha="center", fontsize=5.4, color=INK2, style="italic")
    fig.savefig(OUT / "fig1_architecture.png")
    plt.close(fig)


def fig_membership():
    """Schematic of the fixed membership functions of the three correction inputs. Drawn at the width it is
    inserted at (6.5 in) so labels print at 6.5 pt or more; green, as in Figs. 1 and 2, marks what is fixed at T0."""
    GREEN = "#2E6B3A"
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), sharey=True)
    specs = [
        ("Season (normal temperature\nof the target month)", ["COLD", "MILD", "HOT"],
         ["$q_{1/6}$", "$q_{1/2}$", "$q_{5/6}$"]),
        ("Temperature anomaly\nat the origin", ["COLDER\nTHAN\nNORMAL", "NORMAL", "WARMER\nTHAN\nNORMAL"],
         ["$-\\sigma_a$", "0", "$+\\sigma_a$"]),
        ("Recent base error\n$e = y/b - 1$", ["OVER-\nFORECAST", "ON\nTARGET", "UNDER-\nFORECAST"],
         ["$-\\sigma_e$", "0", "$+\\sigma_e$"]),
    ]
    cs, w = [-1.0, 0.0, 1.0], 0.5
    x = np.linspace(-2.0, 2.0, 400)
    styles = ["-", "--", ":"]
    for ax, (title, labels, ticks) in zip(axes, specs):
        for ls, c, lab in zip(styles, cs, labels):
            ax.plot(x, np.exp(-0.5 * ((x - c) / w) ** 2), ls=ls, color=GREEN, lw=1.5)
            ax.text(c, 1.05, lab, ha="center", va="bottom", fontsize=6.5, color=INK, linespacing=1.05)
        ax.set_xticks(cs, ticks, fontsize=7.5)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(0, 1.62), ax.set_yticks([0, 0.5, 1]), ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=7.4, pad=3, linespacing=1.1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("membership", fontsize=7.4)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_membership.png")
    plt.close(fig)


def fig_tsk_network():
    """Five-layer zero-order TSK network of ST-AFC (condensed: 3 of 27 rule nodes drawn). Drawn at the width it is
    inserted at (6.5 in); green = fixed at T0 (layers 1-3), red = updated (layer 4), as in Figs. 1-3."""
    GREEN, RED, GLINE = "#2E6B3A", "#B23A32", "#7FA889"
    fig = plt.figure(figsize=(6.5, 3.33))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100), ax.set_ylim(1, 59), ax.axis("off")
    xs = [5, 24, 42, 59, 75, 90]
    heads = ["Inputs", "Layer 1\nfuzzification", "Layer 2\nrule firing", "Layer 3\nnormalisation",
             "Layer 4\nconsequents", "Layer 5\noutput"]
    hcol = [INK, GREEN, GREEN, GREEN, RED, INK]
    for x, h, c in zip(xs, heads, hcol):
        ax.text(x, 52.5, h, ha="center", va="top", fontsize=7.2, weight="bold", color=c, linespacing=1.1)

    def tag(x0, x1, text, col):
        ax.plot([x0, x0, x1, x1], [55.6, 56.6, 56.6, 55.6], color=col, lw=0.9)
        w = 0.95 * len(text) + 2.4
        ax.add_patch(FancyBboxPatch(((x0 + x1) / 2 - w / 2, 55.3), w, 2.6, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=col, ec="none", zorder=5))
        ax.text((x0 + x1) / 2, 56.55, text, ha="center", va="center", fontsize=6.3, weight="bold", color="white", zorder=6)
    tag(xs[1] - 7, xs[3] + 7, "FIXED AT T0 (rule wording)", GREEN)
    tag(xs[4] - 6, xs[4] + 6, "UPDATED", RED)

    def node(x, y, label, shape="circle", r=2.3, ec=INK, fc="white", tc=INK, size=7.2):
        if shape == "circle":
            ax.add_patch(plt.Circle((x, y), r, fc=fc, ec=ec, lw=1.0, zorder=3))
        else:
            ax.add_patch(FancyBboxPatch((x - r, y - r), 2 * r, 2 * r, boxstyle="square,pad=0", fc=fc, ec=ec, lw=1.0, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=size, color=tc, zorder=4)

    def line(a, b, ls="-", col=GLINE, lw=0.6):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=lw, ls=ls, zorder=1)

    inputs = [(xs[0], 34, "season"), (xs[0], 21.5, "temp.\nanomaly"), (xs[0], 9, "recent\nerror")]
    terms = {0: ["COLD", "MILD", "HOT"], 1: ["COLDER", "NORMAL", "WARMER"], 2: ["OVER", "ON TGT", "UNDER"]}
    mf = {}
    for j, (x, y, lab) in enumerate(inputs):
        ax.text(x, y, lab, ha="center", va="center", fontsize=7.2, color=INK, linespacing=1.1)
        for k in range(3):
            yy = y + 3.9 * (1 - k)
            mf[(j, k)] = (xs[1], yy)
            line((x + 4.6, y), (xs[1] - 1.6, yy), col="#9A9A9A")
            node(xs[1], yy, "", "square", r=1.6, ec=GREEN)
            ax.text(xs[1] - 2.4, yy, terms[j][k], ha="right", va="center", fontsize=6.3, color=GREEN, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    rules = [(37, (0, 0, 0), "R1"), (21.5, (1, 1, 0), "R13"), (6, (2, 2, 2), "R27")]
    # R_k follows itertools.product order in neurofuzzy/stafc.py: R1=(0,0,0), R13=(1,1,0), R27=(2,2,2)
    for y, combo, lab in rules:
        node(xs[2], y, "$\\Pi$", ec=GREEN, tc=GREEN)
        ax.text(xs[2], y - 3.9, lab, ha="center", fontsize=6.6, color=GREEN, weight="bold")
        for j, k in enumerate(combo):
            line((mf[(j, k)][0] + 1.6, mf[(j, k)][1]), (xs[2] - 2.3, y))
        node(xs[3], y, "N", ec=GREEN, tc=GREEN)
        line((xs[2] + 2.3, y), (xs[3] - 2.3, y))
        for y2, _, _ in rules:
            if y2 != y:
                line((xs[2] + 2.3, y), (xs[3] - 2.3, y2), ls=":")
        node(xs[4], y, f"$c_{{{lab[1:]}}}$", "square", ec=RED, fc="#F8E9E7", tc=RED)
        line((xs[3] + 2.3, y), (xs[4] - 2.3, y), col="#9A9A9A")
        ax.text((xs[3] + xs[4]) / 2, y + 0.9, f"$\\bar{{w}}_{{{lab[1:]}}}$", ha="center", fontsize=6.6, color=INK2)
        line((xs[4] + 2.3, y), (xs[5] - 2.6, 21.5), col="#9A9A9A")
    for yy in (29.5, 14):
        for x, c in zip(xs[2:5], (GREEN, GREEN, RED)):
            ax.text(x, yy, "...", ha="center", va="center", fontsize=9, color=c)
    node(xs[4], 45, "$c_0$", "square", ec=RED, fc="#F8E9E7", tc=RED)
    ax.text(xs[4] - 3.4, 45, "R0 (always on, weight 1)", ha="right", va="center", fontsize=6.4, color=INK2)
    line((xs[4] + 2.3, 45), (xs[5] - 2.6, 21.5), col="#9A9A9A")
    node(xs[5], 21.5, "$\\Sigma$", r=2.6)
    ax.text(xs[5], 16.3, "$c(\\mathbf{z})$", ha="center", fontsize=7.4)
    ax.add_patch(FancyArrowPatch((xs[5] + 2.7, 21.5), (99.6, 21.5), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=INK))
    ax.text(99.6, 24.6, "$\\hat{y}=b(1+c)$", ha="right", va="bottom", fontsize=7.0, color=INK)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(OUT / "fig_tsk_network.png")
    plt.close(fig)


def fig_protocol():
    """Rolling-origin evaluation and update timeline, drawn at the width it is inserted at (6.5 in). Green = fixed at
    T0, red = the rule-percentage update, blue = a forecast (3 months / 13 weeks ahead), as in Figs. 1-4."""
    GREEN, RED = "#2E6B3A", "#B23A32"
    fig = plt.figure(figsize=(6.5, 1.8))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.5), ax.set_ylim(0.34, 2.14), ax.axis("off")
    Y0, Y1 = 1.12, 1.42
    segs = [(0.1, 2.35, "#EFEFEF"), (2.35, 3.25, "#D6D6D6"), (3.25, 6.4, "white")]
    for a, b, fc in segs:
        ax.add_patch(plt.Rectangle((a, Y0), b - a, Y1 - Y0, fc=fc, ec=INK, lw=0.8, zorder=2))
    ax.text(1.225, Y1 + 0.1, "history before $T_0$\nbase trained once, at $T_0$", ha="center", va="bottom",
            fontsize=6.8, color=INK, linespacing=1.15)
    ax.text(2.8, Y1 + 0.24, "expanding-window\nrefits: base errors\nfor the first update", ha="center", va="bottom",
            fontsize=6.5, color=INK, linespacing=1.15)
    # origins
    step = 0.35
    origins = [3.25 + k * step for k in range(8)]
    for o in origins[1:]:
        ax.plot([o, o], [Y0, Y1], color=INK2, lw=0.6, ls="--", zorder=3)
    ax.text(6.36, (Y0 + Y1) / 2, "test period", ha="right", va="center", fontsize=6.5, color=INK2, zorder=4,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    # T0
    ax.plot([3.25, 3.25], [Y0 - 0.16, Y1 + 0.02], color=GREEN, lw=1.8, zorder=4)
    ax.text(3.25, Y0 - 0.2, "$T_0$: first test origin\nterms and rule text fixed", ha="center", va="top", fontsize=6.6,
            color=GREEN, linespacing=1.2)
    # one origin t: the update (red, above) and the forecast (blue, below)
    t = origins[4]
    ax.plot([t, t], [Y0 - 0.06, Y1 + 0.06], color=INK, lw=1.3, zorder=5)
    ax.text(t, Y0 - 0.1, "$t$", ha="center", va="top", fontsize=7.5, color=INK)
    ax.plot([2.35, 2.35, t, t], [Y1 + 0.1, Y1 + 0.16, Y1 + 0.16, Y1 + 0.1], color=RED, lw=1.0, zorder=5)
    ax.text(3.42, Y1 + 0.26, "at every origin $t$ (monthly, or every 4 weeks):\n"
            "re-fit the 28 rule % on all base errors\nwhose targets are already observed by $t$", ha="left", va="bottom",
            fontsize=6.5, color=RED, linespacing=1.2)
    ax.add_patch(FancyArrowPatch((t - 0.05, Y1 + 0.25), (t - 0.005, Y1 + 0.18), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color=RED, shrinkA=0, shrinkB=0))
    target = t + 3 * step
    ax.add_patch(FancyArrowPatch((t, Y0 - 0.02), (target, Y0 - 0.02), arrowstyle="-|>", mutation_scale=8, lw=1.1,
                                 color=BLUE, connectionstyle="arc3,rad=0.45", shrinkA=0, shrinkB=0, zorder=5))
    ax.plot([target, target], [Y0, Y1], color=BLUE, lw=1.0, zorder=4)
    ax.text((t + target) / 2, Y0 - 0.42, "forecast made at $t$ for 3 months\n(PJME) or 13 weeks (PJM RTO) ahead",
            ha="center", va="top", fontsize=6.5, color=BLUE, linespacing=1.2)
    ax.text(1.225, Y0 - 0.2, "Adaptive setting: settings chosen on a\nvalidation period before $T_0$; base\nretrained at each origin",
            ha="center", va="top", fontsize=6.3, color=INK2, style="italic", linespacing=1.2)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(OUT / "fig_protocol.png")
    plt.close(fig)


def fig_series():
    w = aggregate(load_eia_pjm("data"), "W")["load"] / 1000
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    ax.plot(w.index, w.values, color=BLUE, lw=1.0)
    ymax = w.max() * 1.05
    shift = {0: -75, 1: 75}   # P and S are short: move their letters apart and point to the strip
    for i, (k, (a, b)) in enumerate(WINDOWS.items()):
        a, b = pd.Timestamp(a), min(pd.Timestamp(b), w.index[-1])
        ax.axvspan(a, b, color="#000000", alpha=0.04 + 0.04 * (i % 2), lw=0)
        mid = a + (b - a) / 2
        xt = mid + pd.Timedelta(days=shift.get(i, 0))
        ax.text(xt, ymax * 1.012, "PSRNG"[i], ha="center", va="top", fontsize=7.2, weight="bold", color=INK2)
        if i in shift:
            ax.plot([xt, mid], [ymax * 0.985, ymax * 0.955], color=INK2, lw=0.6)
    ax.axvline(pd.Timestamp("2018-07-01"), color=INK2, lw=0.8, ls=":")
    ax.text(pd.Timestamp("2018-06-01"), ymax * 1.012, "validation start", fontsize=6.6, color=INK2, va="top", ha="right")
    ax.set_ylim(w.min() * 0.95, ymax * 1.03)
    ax.set_ylabel("Weekly mean demand (GW)", fontsize=7.6)
    ax.tick_params(labelsize=7.2)
    fig.savefig(OUT / "fig2_pjm_series.png")
    plt.close(fig)


def fig_forecasts():
    """PJM RTO 13-week-ahead forecasts (top) and the trailing 13-week mean absolute error of the two models (bottom),
    both computed from results/stafc/pjm_h13/predictions.csv. Drawn at the width it is inserted at (6.5 in)."""
    P = pd.read_csv("results/stafc/pjm_h13/predictions.csv", index_col=0, parse_dates=True) / 1000
    fr, st = P["ridge (frozen)"], P["ST-AFC + ridge"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.5, 3.35), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1.0], hspace=0.08))
    covid = (pd.Timestamp("2020-03-15"), pd.Timestamp("2020-06-30"))
    for a in (ax, ax2):
        a.axvspan(*covid, color="#000000", alpha=0.08, lw=0)
        a.tick_params(labelsize=7.2)
    ax.plot(P.index, P["actual"], color=INK, lw=1.0, label="Actual")
    ax.plot(P.index, fr, color=ORANGE, lw=0.9, ls="--", label="Frozen ridge")
    ax.plot(P.index, st, color=BLUE, lw=0.9, label="ST-AFC + frozen ridge")
    ax.set_ylabel("Weekly demand (GW)", fontsize=7.6)
    ax.text(covid[1] + pd.Timedelta(days=12), 138, "COVID-19\nshock", fontsize=6.4, color=INK2, va="top", linespacing=1.1)
    ax.set_ylim(68, 141)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.58, 1.02), fontsize=7)
    mfr = (fr - P["actual"]).abs().rolling(13, min_periods=13).mean()
    mst = (st - P["actual"]).abs().rolling(13, min_periods=13).mean()
    ax2.fill_between(P.index, mst, mfr, where=mfr >= mst, color=BLUE, alpha=0.12, lw=0, interpolate=True)
    ax2.plot(P.index, mfr, color=ORANGE, lw=1.0, ls="--")
    ax2.plot(P.index, mst, color=BLUE, lw=1.1)
    ax2.set_ylabel("13-week MAE\n(GW)", fontsize=7.6, linespacing=1.1)
    ax2.set_ylim(0, max(mfr.max(), mst.max()) * 1.4)
    mae_fr = (P["ridge (frozen)"] - P["actual"]).abs().mean() * 1000
    mae_st = (P["ST-AFC + ridge"] - P["actual"]).abs().mean() * 1000
    ax2.text(0.995, 0.95, f"test-period MAE: frozen ridge {mae_fr:,.0f} MW, ST-AFC {mae_st:,.0f} MW",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.6, color=INK)
    fig.align_ylabels((ax, ax2))
    fig.savefig(OUT / "fig3_forecasts_h13.png")
    plt.close(fig)


def fig_rules():
    """Rule percentages over the update origins (PJM RTO, 13 weeks, frozen ridge). Lines are labelled at their right
    end with the rule name and its final value, which matches the rule table shown in Figs. 1 and 2."""
    H = pd.read_csv("results/stafc/pjm_h13/rule_percentages_ridge.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(2.85, 2.4))
    series = [("baseline", "R0", INK, "-", 1.2), ("R13", "R13", BLUE, "-", 1.1), ("R17", "R17", ORANGE, "--", 1.1)]
    ax.axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2020-07-01"), color="#000000", alpha=0.08, lw=0)
    ax.text(pd.Timestamp("2020-07-20"), -15.6, "COVID-19 shock", ha="left", va="bottom", fontsize=6.6, color=INK2)
    ax.axhline(0, color=INK2, lw=0.6)
    end = H.index[-1]
    for col, name, c, ls, lw in series:
        ax.plot(H.index, H[col], color=c, lw=lw, ls=ls)
        v = H[col].iloc[-1]
        ax.text(end + pd.Timedelta(days=45), v, f"{name}  {v:+.1f} %".replace("-", "\u2212"), ha="left", va="center",
                fontsize=7, color=c, weight="bold")
    ax.set_xlim(H.index[0] - pd.Timedelta(days=60), end + pd.Timedelta(days=60))
    ax.set_ylim(-16, 0.8)
    ax.set_ylabel("Rule value (%)", fontsize=7.6)
    ax.tick_params(labelsize=7)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2020, 2027, 2)], [str(y) for y in range(2020, 2027, 2)])
    fig.savefig(OUT / "fig4_rule_values.png")
    plt.close(fig)


def fig_periods():
    r = json.loads(Path("results/stafc/adaptive/pjm_h13/results.json").read_text())
    P = pd.read_csv("results/stafc/adaptive/pjm_h13/predictions.csv", index_col=0, parse_dates=True)
    models = [("ridge (frozen)", "Frozen ridge", ORANGE, "//"),
              ("ST-AFC + ridge", "ST-AFC + frozen ridge", BLUE, ""),
              (r["selected"], "ST-AFC + adaptive base (selected)", AQUA, "..")]
    wins = list(WINDOWS)
    x = np.arange(len(wins))
    bw = 0.26
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for j, (col, lab, c, hatch) in enumerate(models):
        vals = []
        for k in wins:
            a, b = WINDOWS[k]
            m = (P.index >= a) & (P.index < b)
            vals.append(np.mean(np.abs(P.loc[m, col] - P.loc[m, "actual"])) / 1000)
        ax.bar(x + (j - 1) * (bw + 0.02), vals, bw, color=c, hatch=hatch, edgecolor="white", lw=0.5, label=lab)
    ax.set_xticks(x, ["$\\bf{P}$\npre-\nCOVID", "$\\bf{S}$\nCOVID\nshock", "$\\bf{R}$\nrecov-\nery",
                      "$\\bf{N}$\nnormali-\nsation", "$\\bf{G}$\ngrowth\nsurge"], fontsize=7, color=INK, linespacing=1.2)
    ax.set_ylabel("MAE (GW)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    fig.savefig(OUT / "fig5_mae_by_period.png")
    plt.close(fig)


def main():
    fig_membership()
    fig_tsk_network()
    fig_protocol()
    OUT.mkdir(parents=True, exist_ok=True)
    # Fig. 2 (structure) is drawn at print size by make_paper_architecture.py
    import subprocess, sys as _s; subprocess.run([_s.executable, str(Path(__file__).with_name("make_paper_architecture.py"))], check=True)
    fig_series()
    fig_forecasts()
    fig_rules()
    fig_periods()
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
