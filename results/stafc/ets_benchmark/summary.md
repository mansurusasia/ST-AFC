# eTS (evolving Takagi-Sugeno) as the 20th benchmark

Design: PREREGISTRATION.md (written before implementation). Script: scripts/run_ets_benchmark.py; model: neurofuzzy/ets.py.

## Implementation checks (before any forecast was scored)
- Recursive potentials equal the batch formula (max difference 1.1e-15; centre potentials 1.8e-15).
- One-rule eTS (pure recursive least squares) equals batch least squares on the same features
  (MAE 1590 vs 1591 PJM East; 6312 vs 6312 PJM RTO), so the consequent learning is correct.

## Results (test period)
| | PJM East, h = 3 months | PJM RTO, h = 13 weeks |
|---|---|---|
| Radius r (validation) | 0.3 | 0.7 |
| Test MAE (MW) | 1834 | 6697 |
| Above the best model | +48.0 % (best: ANFIS refit, 1239) | +40.0 % (best: ridge+HW average, 4782) |
| Rank among 24 models | 18 | 18 |
| vs seasonal naive | worse (1470) | worse (6247) |
| vs ANFIS (refit) | +48.0 % | +10.6 % |
| DM p vs ST-AFC adaptive | 0.031 (ST-AFC better) | 0.0001 (ST-AFC better) |
| DM p vs ST-AFC frozen ridge | 0.118 | 0.365 |
| Rules during test | 5 (constant) | 6 (constant) |
| Wording turnover per update | 0 % | 0 % |
| Wording fidelity R² (rules read as worded) | −13.24 | 0.37 |
| Update time | 0.4 ms | 1.0 ms |

## Observations
- eTS added all its rules during the pre-test warm-up (PJM East: samples 0, 2, 9, 15, 65; PJM RTO: 0, 1, 16,
  48, 49, 71) and none during the test. In the 2004 algorithm a new sample's potential rarely exceeds the
  existing centres' once many samples have been seen, so the structure effectively stops evolving.
  Later variants with rule ageing and forgetting (e.g. eTS+) were not tested.
- So eTS's wording was stable by accident, not by design, but its rules read as worded did not describe the
  model (R² −13.2 and 0.37): its seven-dimensional rule centres do not sit on clean LOW/MEDIUM/HIGH terms.
- With multiple local linear rules it was less accurate than a single linear model (one-rule RLS).

## Verdict against the pre-stated reading
The claim would be weakened only if eTS had turnover ≤ 5 %, wording fidelity R² ≥ 0.9 and MAE within 7 % of the
best in both cases. eTS met the turnover condition but failed fidelity (−13.2, 0.37) and accuracy (+48 %, +40 %).
**The paper's claim stands.** eTS is reported as the 20th benchmark.
