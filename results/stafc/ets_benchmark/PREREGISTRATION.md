# eTS as the 20th benchmark: pre-registered design

Written 2026-12-17, before eTS was implemented or run. eTS (Angelov & Filev 2004) is the standard evolving
Takagi-Sugeno system: it adds and replaces rules online, so it is the natural fuzzy competitor for data that
drift. The result is reported whichever way it goes.

## Model (implemented from the published algorithm; no external package)
- First-order TS rules; Gaussian membership exp(−(4/r²)·‖x − x*‖²) on min-max scaled inputs.
- Rule centres from recursive potential-based clustering in the joint input-output space z = [x, y]:
  potential P_k(z_k) = (k−1) / ((k−1)(ϑ_k+1) + σ_k − 2ν_k); existing centres updated recursively.
  If P_k(z_k) exceeds every centre's potential: replace the nearest centre when
  P_k(z_k)/max_i P(z_i*) − δ_min/r ≥ 1, otherwise add a rule (θ_new = firing-weighted mean of θ_i, C = Ω·I).
- Consequents by locally (fuzzily) weighted recursive least squares, Ω = 1000.
- Implementation check before any forecast: recursive potentials must equal the batch formula
  P(z_k) = 1 / (1 + (1/(k−1)) Σ_{l<k} ‖z_k − z_l‖²) to 1e-9.

## Inputs, target and protocol (identical to ANFIS)
Same 7 features (last-load ratio, trend, normal temperature, temperature anomaly, growth, month sin/cos) and
the same ratio target y / y_same_period_last_year. Scaling fixed from data known at the starting origin.
eTS is a streaming learner: at the starting origin it reads all samples whose targets are known, in time
order; at every update origin (monthly / four-weekly) it reads only the newly known samples and then
forecasts the next block. It is never refitted from scratch.

## Tuning (validation only)
Radius r ∈ {0.2, 0.3, 0.4, 0.5, 0.7}, chosen by validation MAE (PJM East 2010-01 to 2012-12; PJM RTO
2018-07 to 2019-12), then fixed for the test.

## Outcomes (test period; PJM East h = 3 months, PJM RTO h = 13 weeks)
1. Accuracy: MAE, % above the best of the existing 19 benchmarks and ST-AFC variants, DM p-value against
   ST-AFC (frozen ridge and the adaptive model selected in the paper).
2. Rule count over time.
3. Wording turnover, exactly as for ANFIS: each rule centre snapped to LOW/MEDIUM/HIGH terms fixed at the
   first test origin (1/6, 1/2, 5/6 quantiles); turnover = 1 − |rules_t ∩ rules_{t−1}| / max(|rules_t|, |rules_{t−1}|)
   per update; share of updates with any change.
4. Wording fidelity, exactly as for ANFIS: replace each rule's membership by the named terms (same
   consequents) and compute R² against the deployed eTS output over the next block.

## Pre-stated reading
The paper's claim (ST-AFC is the only model whose published rules stay worded the same and faithful, at an
accuracy within 7 % of the best) is weakened if, in both cases, eTS has mean wording turnover ≤ 5 %,
wording-fidelity R² ≥ 0.9 and MAE within 7 % of the best model. Otherwise eTS is reported as a benchmark
and the claim stands. Nothing is changed after the test is scored.
