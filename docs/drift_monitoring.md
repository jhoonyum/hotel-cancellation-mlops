# Drift monitoring: threshold and alert level

Code: `src/monitoring/drift.py` (the report) and `src/monitoring/calibrate.py` (the calibration).
Numbers: `docs/drift_calibration.json`, from `python -m src.monitoring.calibrate`. Train and validation
only; `data/holdout/` is never read.

## What the report checks

Evidently 0.7.23 data drift on the 15 model inputs (`DEFAULT_FEATURES`) without the three calendar columns,
which differ between any two time windows by design (`docs/eda_findings.md`, section 6). Each column gets a
distance score (larger = more different). A column **drifts** when its score is at or above the per-column
`threshold`. The report **alerts** when the share of drifted columns is at or above `alert_share` (the share
rule), or when any single column scores at or above `severe_threshold` (the severe rule, added after the
stress test showed that the share rule misses one broken column, see `docs/stress_test.md`). All three are
parameters of `drift_report`. An input quality check (`src/monitoring/quality.py`) runs before drift.

The methods are pinned per column: Wasserstein (normed) for numeric columns with more than 5 values in the
reference, Jensen-Shannon for the others. These are Evidently's choices for windows over 1,000 rows, so the
scores match the EDA study. Left to its defaults, Evidently switches to p-value tests for smaller windows,
and there a column drifts when the value falls *below* the threshold. The same threshold would then flag the
opposite case.

## Calibration on clean data

Reference: all train (78,703 rows). Current: 14 clean windows, all from validation (January to March
2017): the full quarter, each month, and ten random 1,000-row samples standing in for smaller
production batches. None of them should alert.

| Threshold | Most columns drifted in a clean window | Columns that drift on clean data | Alert at (columns of 15) | Eligible |
|---|---|---|---|---|
| 0.10 | 9 | 10 different columns | 11 | no |
| 0.15 | 6 | 7 different columns | 8 | no |
| **0.20** | **3** (January) | `lead_time`, `adr`, `adults` | **5** | **yes** |
| 0.25 | 2 | `lead_time`, `adr` | 4 | yes |
| 0.30 | 2 | `lead_time`, `adr` | 4 | yes |

Rule, applied in code: alert at the most columns drifted in any clean window, plus one (the minimum for
clean data to stay silent), plus one column of headroom. A threshold is eligible if that count is at most a
third of the columns, so an alert does not need most of the data to shift. Pick the smallest eligible
threshold, which is the most sensitive per column.

## Choice: threshold 0.2, alert share 0.33, severe level 0.75

- **Threshold 0.2.** At Evidently's default of 0.1, clean windows flag up to 9 of 15 columns, which is the
  false alarm already reported in the EDA. At 0.15, January alone flags 6. At 0.2, clean data flags only
  `lead_time` and `adr` (0.38 and 0.36 on the full quarter, a real seasonal difference from a train set
  that covers every month), plus `adults` in January (0.204, just above the threshold). Thresholds 0.25 and
  0.3 flag the same two columns, so they add little specificity and lose sensitivity.
- **Alert share 0.33**, which means 5 or more of the 15 columns. The worst clean window flags 3, so 4 would
  already stay silent. The extra column is headroom, because three winter months do not show every
  season. 0.33 is 5/15 rounded down, so 4 drifted columns (26.7%) stay silent and 5 (33.3%) alert.
  Evidently's own default (`drift_share` 0.5) would need 8 columns.

- **Severe level 0.75.** The highest score any column reaches in a clean window is 0.495 (`lead_time` in
  January). That times 1.5, rounded up, is 0.75. The quality tolerance (0.2% of rows) is set the same way.
  Both are explained in `docs/stress_test.md`.

With these settings, none of the 14 clean windows alerts (checked by the script). The values are the
defaults in `src/monitoring/drift.py` and `src/monitoring/quality.py`, and a test checks they match the JSON.

## Caveats

- `lead_time` and `adr` drift on clean data. Read a per-column flag on either one as seasonal unless other
  columns move with it. The share rule counts columns, so these two alone never trigger it, and their clean
  scores (at most 0.495) stay below the severe level.
- The calibration only covers January to March. Summer traffic could flag more columns, and the first
  clean production window (the stage 4 baseline validation) should be checked against this alert level
  before the level is trusted.
- Distances on small windows are noisier. In the synthetic test data, a 20-row sample drawn from the same
  distribution as the reference already flags `lead_time` and `adr`. Batches of about 1,000 rows or more
  behave like the calibration samples.
- Sensitivity to corrupted data is measured in the stress test dry run (`docs/stress_test.md`).
