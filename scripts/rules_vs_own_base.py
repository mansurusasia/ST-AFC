"""Cost of adding the ST-AFC rules to an adaptive base: each ST-AFC variant vs the same base without rules.

Writes results/stafc/adaptive/rules_vs_own_base.json (MAE change %, 5 % non-inferiority p, DM p).

    python scripts/rules_vs_own_base.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurofuzzy.monthly import diebold_mariano, noninferiority_p  # noqa: E402

H = {"pjme_h1": 1, "pjme_h3": 3, "pjm_h4": 4, "pjm_h13": 13}
PAIRS = [("ST-AFC + ridge (refit)", "Ridge (refit)"), ("ST-AFC + Holt-Winters", "Holt-Winters (ETS)"),
         ("ST-AFC + ridge+HW combo", "ridge+HW combo (no rules)")]
out = {}
for c, h in H.items():
    P = pd.read_csv(f"results/stafc/adaptive/{c}/predictions.csv", index_col=0)
    y = P["actual"].to_numpy()
    sel = json.loads(Path(f"results/stafc/adaptive/{c}/results.json").read_text())["selected"]
    out[c] = {}
    for a, b in PAIRS:
        ea, eb = P[a].to_numpy() - y, P[b].to_numpy() - y
        out[c][a] = {"vs": b, "MAE_change_%": float((np.abs(ea).mean() / np.abs(eb).mean() - 1) * 100),
                     "noninferior_p_5pct": float(noninferiority_p(ea, eb, h)),
                     "DM_p": float(diebold_mariano(ea, eb, h)), "selected": a == sel}
Path("results/stafc/adaptive/rules_vs_own_base.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
