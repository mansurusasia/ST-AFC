"""ST-AFC structure for the paper (Fig. 2), drawn at print size: 6.5 in wide and inserted at 6.5 in, so no text is
smaller than about 6.2 pt in the Word file. Colours match Fig. 1: green = fixed at T0 (terms, rule text),
red = updated (rule percentages and the update loop).

    .venv/bin/python scripts/make_paper_architecture.py   -> paper/figures/fig1_architecture.png
The slide version is still made by scripts/make_slide_architecture.py (without --paper).
Previous paper version (11 in canvas): paper/figures/fig1_architecture_before_print.png
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig1_architecture.png"
INK, MUTED, GREY, TINT = "#111111", "#4A4A4A", "#6E6E6E", "#F2F2F2"
BASEC = "#2B2B2B"
GREEN, RED = "#2E6B3A", "#B23A32"
GREEN_BG, RED_BG = "#E8F1EA", "#F8E9E7"
DASH = (0, (3.5, 2))
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
W, H = 6.5, 3.95
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def T(x, y, s, size=6.8, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", INK); kw.setdefault("zorder", 6)
    return ax.text(x, y, s, fontsize=size, **kw)


def box(x, y, w, h, title, fill="white", edge=INK, tc=INK, dashed=False, lw=1.1, ts=7.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill, ec=edge,
                                lw=lw, ls=DASH if dashed else "-", zorder=2))
    T(x + w / 2, y + h - 0.1, title, ts, color=tc, weight="bold", va="top")


def arrow(p, q, color=INK, ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, ls=ls, zorder=3,
                                 shrinkA=0, shrinkB=0))


def lab(x, y, s, color=INK, ha="center", va="bottom", size=6.6):
    T(x, y, s, size, ha=ha, va=va, color=color, style="italic")


def tag(x, y, s, fill):
    w = 0.062 * len(s) + 0.14
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.08), w, 0.16, boxstyle="round,pad=0,rounding_size=0.04", fc=fill,
                                ec="none", zorder=7))
    T(x, y - 0.003, s, 6.2, color="white", weight="bold", zorder=8)


# ---------------------------------------------------------------- lanes
LANES = ((3.22, 3.92, "BASE", BASEC), (1.05, 3.14, "CORRECTION", GREY), (0.04, 0.97, "UPDATE", RED))
for y0, y1, t, c in LANES:
    ax.add_patch(Rectangle((0.03, y0), 0.15, y1 - y0, fc=c, ec="none", zorder=1))
    T(0.105, (y0 + y1) / 2, t, 6.2, rotation=90, color="white", weight="bold")

AX, AW = 0.27, 1.2          # inputs column
MX, MW = 1.61, 1.32          # membership column
RX, TW, CW = 3.07, 1.34, 0.36  # rule table
RW = TW + CW
NX = 5.08                    # operator column (× and Σ)
EX, EW = 5.35, 1.11          # output column

# ---------------------------------------------------------------- base lane
YB, BY, BH = 3.57, 3.27, 0.6
box(AX, BY, AW, BH, "Base inputs", fill=TINT)
T(AX + AW / 2, BY + 0.21, "month, same month last\nyear, latest demand,\ntrend, temp. anomaly", 6.3, linespacing=1.12)
box(MX, BY, MW, BH, "Base forecaster", fill=BASEC, edge=BASEC, tc="white")
T(MX + MW / 2, BY + 0.2, "ridge / GBM / MLP\nfrozen or retrained", 6.7, color="white", linespacing=1.2)
arrow((AX + AW, YB), (MX, YB))
ax.add_patch(Circle((NX, YB), 0.15, fc=BASEC, ec="none", zorder=4))
T(NX, YB - 0.005, "×", 11, color="white", weight="bold")
arrow((MX + MW, YB), (NX - 0.15, YB)); lab((MX + MW + NX) / 2, YB + 0.03, "base forecast b")
box(EX, BY, EW, BH, "Forecast", lw=1.5)
T(EX + EW / 2, BY + 0.2, "ŷ = b × (1 + c)", 7.6)
arrow((NX + 0.15, YB), (EX, YB))

# ---------------------------------------------------------------- correction lane
CY, CH = 1.17, 1.66
box(AX, CY, AW, CH, "Correction inputs z", fill=TINT, ts=7.2)
ROWY = [2.38, 1.92, 1.46]
for y, s in zip(ROWY, ("season\n(normal temp.)", "temperature\nanomaly", "recent base\nerror")):
    T(AX + AW / 2, y, s, 6.7, linespacing=1.15)
box(MX, CY, MW, CH, "Membership terms", edge=GREEN, lw=1.4)
terms = (("COLD", "MILD", "HOT"), ("COLDER", "NORMAL", "WARMER"), ("OVER", "ON TGT", "UNDER"))
xs = np.linspace(-1.6, 1.6, 120)
for y, tt in zip(ROWY, terms):
    y0 = y - 0.07; x0, x1 = MX + 0.06, MX + MW - 0.06
    for m in (-1.15, 0, 1.15):
        g = np.exp(-0.5 * ((xs - m) / 0.42) ** 2)
        ax.plot(x0 + (xs + 1.6) / 3.2 * (x1 - x0), y0 + 0.17 * g, color=GREEN, lw=0.9, zorder=4)
    ax.plot([x0, x1], [y0, y0], color=GREEN, lw=0.6, zorder=4)
    for m, s in zip((-1.15, 0, 1.15), tt):
        T(x0 + (m + 1.6) / 3.2 * (x1 - x0), y0 - 0.075, s, 5.7, color=MUTED)
    arrow((AX + AW, y), (MX, y), lw=0.9)
tag(MX + MW / 2, CY + CH, "FIXED AT T0", GREEN)

# rule table
rows = [("R0", "always (baseline)", "$c_{0}$"), ("R1", "COLD, COLDER, OVER", "$c_{1}$"), ("", "⋯", "⋯"),
        ("R13", "MILD, NORMAL, OVER", "$c_{13}$"), ("", "⋯", "⋯"), ("R27", "HOT, WARMER, UNDER", "$c_{27}$")]
rh = 0.2; RB = 1.22; top = RB + rh * (len(rows) + 1)
T(RX + RW / 2, 2.98, "Rule table", 7.8, weight="bold")
ax.add_patch(Rectangle((RX, RB), TW, top - RB, fc=GREEN_BG, ec=INK, lw=0.9, zorder=3))
ax.add_patch(Rectangle((RX + TW, RB), CW, top - RB, fc=RED_BG, ec=INK, lw=0.9, zorder=3))
T(RX + TW / 2, top - rh / 2, "IF … (fixed text)", 6.4, weight="bold", color=GREEN)
T(RX + TW + CW / 2, top - rh / 2, "THEN", 6.4, weight="bold", color=RED)
ax.plot([RX, RX + RW], [top - rh, top - rh], color=INK, lw=0.7, zorder=4)
for i, (r, txt, c) in enumerate(rows):
    y = top - rh * (i + 1.5)
    if r:
        T(RX + 0.05, y, r, 6.2, ha="left", weight="bold", color=GREEN)
    T(RX + 0.27 if r else RX + TW / 2, y, txt, 6.1, ha="left" if r else "center", color=GREEN)
    T(RX + TW + CW / 2, y, c, 7.0, color=RED)
tag(RX + TW / 2, top + 0.13, "FIXED AT T0", GREEN)
tag(RX + TW + CW / 2 + 0.03, top + 0.13, "UPDATED", RED)
arrow((MX + MW, 2.1), (RX, 2.1), GREEN); lab((MX + MW + RX) / 2, 2.13, r"$\bar{w}_r$", INK, size=7.2)

# weighted sum -> c -> ×
SY = 2.2
ax.add_patch(Circle((NX, SY), 0.15, fc="white", ec=INK, lw=1.1, zorder=4))
T(NX, SY, "Σ", 8.5)
arrow((RX + RW, SY), (NX - 0.15, SY))
arrow((NX, SY + 0.15), (NX, YB - 0.15))
lab(NX + 0.08, 2.72, "correction\n" + r"$c = c_0 + \Sigma_r\,\bar{w}_r c_r$", INK, ha="left", va="center", size=6.6)
# explanation
box(EX, CY, EW, 0.78, "Explanation", lw=1.5)
T(EX + EW / 2, CY + 0.29, "rule table as\npublished, baseline\n+ top-2 rules", 6.4, linespacing=1.15)
arrow((RX + RW, 1.5), (EX, 1.5))

# ---------------------------------------------------------------- update lane
UY, UH = 0.12, 0.72
box(EX, UY, EW, UH, "Observed\ndemand y", fill=TINT, edge=RED, tc=RED)
T(EX + EW / 2, UY + 0.17, "e = y / b − 1\n(targets known)", 6.3, linespacing=1.15)
box(RX, UY, RW, UH, "Periodic update", edge=RED, tc=RED, dashed=True, lw=1.4)
T(RX + RW / 2, UY + 0.24, "re-fit only " + r"$c_0 \ldots c_{27}$" + " (ridge\nLS on e), every month\nor 4 weeks", 6.3,
  linespacing=1.15)
arrow((EX, UY + 0.36), (RX + RW, UY + 0.36), RED, ls=DASH); lab((EX + RX + RW) / 2, UY + 0.39, "errors e", RED)
cx = RX + TW + CW / 2
arrow((cx, UY + UH), (cx, RB), RED, ls=DASH, lw=1.3)
# recent errors feed back as an input
ax.plot([RX, AX + AW / 2, AX + AW / 2], [UY + 0.2, UY + 0.2, CY - 0.1], color=RED, lw=1.0, ls=DASH, zorder=1)
arrow((AX + AW / 2, CY - 0.12), (AX + AW / 2, CY), RED, lw=1.0)
lab((AX + AW / 2 + RX) / 2 + 0.2, UY + 0.23, "recent errors → input z", RED)

fig.savefig(OUT, dpi=300, facecolor="white")
print("wrote", OUT)
