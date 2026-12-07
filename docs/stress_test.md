# Stress test: how monitoring reacts to corrupted data (validation dry run)

Code: `src/monitoring/corruptions.py` (scenarios), `src/monitoring/quality.py` and `src/monitoring/monitor.py`
(the checks), `src/monitoring/simulate.py` (this run). Numbers: `docs/stress_test_results.json`; figure:
`docs/figures/fig8_stress_test.png`.

This is a dry run. The syllabus stress test corrupts the test split and sends it to the deployed API. Here the
validation quarter (12,828 rows) is corrupted and checked offline against train, so the monitor can be built
and tuned without reading `data/holdout/`. The run against the API happens at production validation.

## The first result: the share rule alone misses every corruption

The drift alert calibrated on clean data (`docs/drift_monitoring.md`) fires when at least 5 of the 15
monitored columns drift. A broken feed usually breaks one or two columns, so **none of the 15 scenarios
below raised that alert**. There were three reasons:

- **Too few columns.** Drift share stays at 2 to 4 of 15, and two of those (`lead_time`, `adr`) drift on
  clean data anyway. Multiplying `adr` by 100 changes nothing in the count, because `adr` was already
  counted.
- **Missing values are skipped.** Evidently drops missing values before scoring, so 20% of `lead_time`
  missing leaves its score unchanged (0.382 against 0.383 clean).
- **Broken schemas crash instead of alerting.** A missing or renamed column, text in a numeric column, or a
  fully empty column makes the drift report raise an error.

## The monitor now has two layers

1. **Input quality** (`quality.py`): every monitored column is compared with a profile of train. A column
   fails when it is absent, a numeric column is not numeric, or more than the tolerance share of rows are
   outside the train range, carry a category never seen in train, or are missing (beyond the train rate).
2. **Drift** (`drift.py`), now with two rules:
   - **Share rule:** unchanged.
   - **Severe rule (new):** any single column scoring at or above the severe level alerts on its own.

   Drift is skipped when quality finds a column that cannot be scored, and the quality issues raise the
   alert instead (`monitor.py`).

Both new levels come from the same 14 clean validation windows as the share rule (`calibrate.py`), never from
the corruptions:

| Level | Rule | Clean data | Value |
|---|---|---|---|
| Severe drift score | highest clean score x 1.5, rounded up to 2 decimals | 0.495 (`lead_time`, January 2017) | **0.75** |
| Quality tolerance | worst clean share of rows breaking a check x 5, rounded up to 0.1% | 0.02% (one negative `adr` in March) | **0.2% of rows** |

With all levels in place, none of the 14 clean windows alerts. Neither does the clean control in this run.

## Results

![Stress test](figures/fig8_stress_test.png)

| Scenario | Kind | Quality issue | Top drift score | Rules that fire |
|---|---|---|---|---|
| clean validation (control) | control | none | 0.38 (`lead_time`) | none |
| `adr` x100, 5% of rows | out of bounds | 4.1% out of range | 8.2 | quality, severe |
| `adr` x100, all rows | out of bounds | 80% out of range | 160 | quality, severe |
| `lead_time` x24, all rows | out of bounds | 54% out of range | 13.9 | quality, severe |
| negative `adults`, 5% of rows | out of bounds | 5% out of range | 0.40 | quality |
| swap weekend and week nights | swapped columns | 0.2% out of range | 1.56 | quality, severe |
| swap `lead_time` and `adr` | swapped columns | none | 1.03 | severe |
| swap `market_segment` and `distribution_channel` | swapped columns | 78% and 81% unseen | 0.75 | quality, severe |
| swap `adults` and `children` | swapped columns | none | 2.85 | severe |
| `adr` dropped | schema change | column missing | skipped | quality |
| `lead_time` renamed | schema change | column missing | skipped | quality |
| `lead_time` as text ("12 days") | schema change | wrong type | skipped | quality |
| `hotel` upper-case | schema change | 100% unseen | 0.83 | quality, severe |
| unknown `meal` code, 5% of rows | unseen category | 5% unseen | below 0.2 | quality |
| `lead_time` missing, 20% of rows | missing values | 20% missing | 0.38 | quality |
| `customer_type` missing, all rows | missing values | all missing | skipped | quality |

All 15 corruptions alert and the control stays silent. The two layers cover different failures:

- **Quality alone catches** schema changes, missing values and small shares of bad rows (5% negative
  `adults` scores only 0.40, below the severe level).
- **Severe drift alone catches** swaps whose values stay inside the train ranges and categories
  (`lead_time` and `adr`, `adults` and `children`). The margins are clear: 1.03 and 2.85 against 0.75.
- **The share rule never fires.** It is kept for broad, real-world shifts that move many columns a little.
  Nothing here simulates one.

## Caveats

- The quality profile uses the observed train range. A legitimate value just outside it (a lead time of
  740 days against a train maximum of 737) counts as out of range. Below 0.2% of rows it is tolerated;
  above, it alerts, and the profile may need widening.
- The `market_segment` and `distribution_channel` swap scores 0.75 on drift, right at the severe level. Here
  it is caught robustly by quality (unseen categories), not by drift.
- Every scenario corrupts the full validation quarter. Smaller batches give noisier drift scores
  (`docs/drift_monitoring.md`), while the quality checks behave the same at any size.
- These are deliberate, fairly blunt corruptions. Subtle ones (a small bias on one column) would need the
  share rule or a per-column trend over several batches.
