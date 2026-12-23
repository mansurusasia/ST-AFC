# ST-AFC: stable-text adaptive fuzzy correction

Code, data and results for the paper "ST-AFC: A Stable-Text Adaptive Fuzzy Correction for Explainable Seasonal Electricity Demand Forecasting Under Demand Shifts".

ST-AFC multiplies any base forecast by (1 + c), where c comes from a zero-order Takagi-Sugeno layer with 27 fixed rules (season × temperature anomaly × recent base error) and one baseline rule. Each update re-estimates only the 28 rule percentages by penalised least squares. The rule wording and membership functions never change. The model is in [neurofuzzy/stafc.py](neurofuzzy/stafc.py).

## Setup

Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

## Reproducing the paper

Run from the repository root. Each step writes to `results/stafc/`. The paper uses two cases: `pjme_h3` (PJM East, 3 months ahead) and `pjm_h13` (PJM RTO, 13 weeks ahead).

```bash
C="--cases pjme_h3 pjm_h13"
.venv/bin/python scripts/run_stafc_study.py $C            # ST-AFC on frozen bases (Table 3, Figs. 7-9)
.venv/bin/python scripts/run_existing_comparison.py $C    # existing models (Tables 4-5)
.venv/bin/python scripts/run_review_checks.py             # fidelity, wording turnover (Table 7)
.venv/bin/python scripts/run_adaptive_base_study.py $C    # validation-selected ST-AFC (Table 6)
.venv/bin/python scripts/run_strong_base_study.py $C      # adaptive bases used for Fig. 10
.venv/bin/python scripts/rules_vs_own_base.py
.venv/bin/python scripts/run_ets_benchmark.py             # evolving TS benchmark
.venv/bin/python scripts/run_fixed_premise_benchmark.py   # ANFIS with fixed premises
.venv/bin/python scripts/run_holm_correction.py           # Holm-adjusted DM p-values
.venv/bin/python scripts/run_explain_accuracy.py          # accuracy vs fidelity
.venv/bin/python scripts/run_tree_surrogate.py
.venv/bin/python scripts/make_paper_figures.py
.venv/bin/python scripts/make_explain_accuracy_figure.py  # Fig. 10
```

The results of every step are already included, so later steps can be run on their own. Random seeds are fixed. LightGBM on macOS needs `brew install libomp`.

## Data

See [data/README.md](data/README.md). All data are public and included.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data keep the licences of their sources.
