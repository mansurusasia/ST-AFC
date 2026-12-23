# Stronger post-hoc explainer for Fig. 9 (design fixed before running, 2026-12-13)

Reviewer concern (deep review, R5-1): the 28-rule grid surrogate may be a weak explainer.
Added: a depth-3 regression tree (≤ 8 leaves, min 5 samples per leaf) fitted to the same target
as the grid surrogate (model output / seasonal-naive − 1), on readable features known at the
origin: season normal temperature, temperature anomaly, recent relative error of the model
(mean of last k known), month, recent growth, last demand / same period last year, trend.
Refitted at every ST-AFC update on all outputs known at the origin; scored by R² on the next
block (same procedure as the grid surrogate). Depth 5 is reported as a sensitivity check.
Fig. 9 uses, for each model without rules, the better of the grid surrogate and the depth-3
tree. Whatever the result, the figure and text are updated to match.
