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

## Through the deployed API (validation rehearsal)

Code: `src/monitoring/production.py`. Numbers: `docs/production_check_val.json`, from
`python -m src.monitoring.production --api http://127.0.0.1:8000` with the API serving the champion
(v1.0.0, threshold 0.77). The output names the model it checked (registry version, semver, threshold and
MLflow run ID, from `--tracking-uri`), and the check stops if `/health` reports a different version.
With `--log`, each batch also records `log_bytes`, the byte range of its lines in the prediction log, so
later steps can read back exactly that batch even if the log was not empty before the run.

The same 15 scenarios, now sent to the running API in chunks of 1,000 bookings. The API's schema (`src/serving/schemas.py`) rejects rows it
can't score with a 422 that names each row and field. The check counts those, then monitors the rows the API
actually scored: from its prediction log when one is given (PR #10), else from the accepted rows. A third
rule joins quality and drift: **api_rejected**, when more than the quality tolerance (0.2% of rows) is
rejected.

| Scenario | Rejected by the API | Rules that fire |
|---|---|---|
| clean validation (control) | 0 of 12,828 | none |
| `adr` x100, 5% / all rows | 0 | quality, severe |
| `lead_time` x24, all rows | 0 | quality, severe |
| negative `adults`, 5% of rows | 639 (`adults`) | api_rejected |
| swap weekend and week nights | 0 | quality, severe |
| swap `lead_time` and `adr` | 5,017 (`lead_time`: fractional values) | api_rejected, severe, share |
| swap `market_segment` and `distribution_channel` | 0 | quality, severe |
| swap `adults` and `children` | 0 | severe |
| `adr` dropped, `lead_time` renamed, `lead_time` as text | all 12,828 | api_rejected |
| `hotel` upper-case | 0 | quality, severe |
| unknown `meal` code, 5% of rows | 0 | quality |
| `lead_time` missing, 20% of rows | 2,566 (`lead_time`) | api_rejected |
| `customer_type` missing, all rows | all 12,828 | api_rejected |

All 15 alert and the control stays silent. What changes from the offline dry run:

- **The schema is the first line of defence.** Six scenarios never reach the model. For them, the rejection
  count is the signal, so it needs a place on the dashboard and an alert rule of its own.
- **Rejection can bias what reaches the monitor.** In the `lead_time` and `adr` swap, the API keeps only
  the 7,811 rows whose `adr` was a whole number. That is a different mix of bookings, so nights and adults
  drift too (0.26 to 0.27). The share rule fires for the first time, on a real side effect of filtering.
- **A partly rejected batch can look clean afterwards.** With 5% negative `adults`, the rows that get
  through are clean, so quality and drift are silent; only api_rejected fires.

This used validation data. The production run is the same command with `--split test --confirm-holdout`
and `--log` (next section); `load_holdout` refuses to read `data/holdout/` without that confirmation.

## On the test split (the production run)

Numbers: `docs/production_check_test.json` and `docs/production_check_test_output.txt` (#21). Run once, on
2026-12-06, on the docker compose stack: the API served the frozen champion v1.1.0 (registry version 2,
threshold 0.74, run `46fe3c84`), every batch was read back from the prediction log (#10), and Prometheus
and Grafana (#16) ran alongside. The command was the rehearsal's with `--split test --confirm-holdout`. Each
batch is the 27,859 test bookings (April to August 2017). Nothing was retuned on these results.

| Scenario | Rejected by the API | Rules that fire | What the clean batch does not have |
|---|---|---|---|
| clean test (control) | 0 of 27,859 | severe (`adr` 0.754) | (the baseline) |
| `adr` x100, 5% / all rows | 0 | quality, severe | quality (`adr` out of range); `adr` 14.1 / 270 |
| `lead_time` x24, all rows | 0 | quality, severe | quality; `lead_time` 28.3 |
| negative `adults`, 5% of rows | 1,392 (`adults`) | api_rejected, severe | api_rejected |
| swap weekend and week nights | 0 | severe, share | share (5 columns); weekend nights 1.79 |
| swap `lead_time` and `adr` | 11,232 (`lead_time`) | api_rejected, severe | api_rejected |
| swap `market_segment` and `distribution_channel` | 0 | quality, severe, share | quality (unseen categories), share |
| swap `adults` and `children` | 0 | severe, share | share; `adults` 2.75 |
| `adr` dropped, `lead_time` renamed, `lead_time` as text | all 27,859 | api_rejected | api_rejected |
| `hotel` upper-case | 0 | quality, severe | quality (unseen `hotel`); `hotel` 0.83 |
| unknown `meal` code, 5% of rows | 0 | quality, severe | quality (unseen `meal`) |
| `lead_time` missing, 20% of rows | 5,572 (`lead_time`) | api_rejected, severe | api_rejected |
| `customer_type` missing, all rows | all 27,859 | api_rejected | api_rejected |

What the test split shows:

- **All 15 corruptions alert, and so does the clean control.** Clean summer `adr` scores 0.754 against the
  severe level of 0.75, the seasonal alert written down before the run (`docs/drift_monitoring.md`). On
  this split, "it alerted" no longer separates corrupted from clean data.
- **Every corruption still fires something the clean batch does not**: a quality issue, API rejections, the
  share rule, or a severe score on a column other than `adr`. Read against the clean baseline, monitoring
  tells all 15 apart from clean summer traffic.
- **The share rule fires for three swaps here, against one on validation.** Clean summer data already drifts
  on 3 columns (`adr`, `lead_time` 0.27, `total_of_special_requests` 0.26), so a swap only has to add two
  more to reach 5 of 15. Part of that is the season, not the corruption.
- **Rejections scale with the data, as expected:** 1,392 is 5.0% and 5,572 is 20.0% of 27,859. The
  `lead_time` and `adr` swap loses 11,232 rows (40%, against 39% on validation).

### Live monitoring during the run

Screenshots in `docs/screenshots/test_run_*.png` (#21): the Prometheus target, the Grafana dashboard as the
run ended and 10 minutes later, and the alerts.

- **InputRejectionsHigh** (pending 21:10:51 to 21:15:36) and **UnseenCategoriesHigh** (pending 21:10:51 to
  21:25:36) did not fire: the batches went through in a few minutes, so the conditions cleared before their
  `for:` durations (5 and 15 minutes). The offline check above caught both kinds of problem. For short bursts
  like this run, the `for:` durations are too long.
- **FlaggedShareOutOfRange fired at 21:40:39**: 23.0% of the bookings scored in the hour were flagged,
  against the 20% upper limit. That figure covers every batch, corrupted ones included; the clean batch alone
  flagged 21.3% (`docs/production_performance_test.json`, #19), also above the limit. The band was set from
  v1.0.0's 9.9% on validation; v1.1.0 flags 12.7% there, and summer has more cancellations (41.1% against
  33.4%). Reported as is. For production, the band should come from the serving champion on new clean data.
- The prediction log missed nothing: 0 log write errors, and every batch's log lines matched what the API
  scored.

Model performance on the same clean batch (#19): cost 318.0 per 1,000 bookings against 411.5 for flagging
nothing (22.7% saved; 25.6% on validation), PR-AUC 0.771 (0.737 on validation). The relative saving fell
because false alarms tripled at the frozen 0.74 threshold: the false-positive rate rose from 2.1% to 6.8%
and precision fell from 0.89 to 0.81. False alarms account for 52.1 of the 69.6 rise in cost per 1,000
bookings. That is the model-side half of what FlaggedShareOutOfRange caught.
