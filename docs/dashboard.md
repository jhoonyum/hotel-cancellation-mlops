# Live monitoring: Grafana dashboard and Prometheus alerts

Files: `docker/prometheus/prometheus.yml` (scrape config), `docker/prometheus/alerts.yml` (alert rules),
`docker/grafana/provisioning/` (data source, dashboard loader), `docker/grafana/dashboards/hotel-api.json`
(the dashboard). They read the metrics the API exposes at `/metrics` (PR #10). `tests/test_dashboards.py`
checks that they parse, agree with each other, and use only those metrics.

There are two kinds of monitoring here:

- **Live** (this page): Prometheus scrapes the API every 15 s. Grafana shows requests, rejections,
  predictions and latency, and alert rules fire within minutes.
- **Batch** (`src/monitoring/`): the drift and quality checks run on the prediction log, a batch at a time
  (`docs/stress_test.md`).

## Alerts

| Alert | Fires when | Level and where it comes from |
|---|---|---|
| ApiDown | Prometheus can't scrape the API for 1 min | critical |
| ApiServerErrors | any 5xx for 5 min | critical |
| InputRejectionsHigh | more than 0.2% of prediction requests rejected (422) for 5 min | the calibrated quality tolerance; 0 rejections on clean validation through the API. 6 of 15 stress-test corruptions only show up here |
| UnseenCategoriesHigh | unseen category values in more than 0.2% of scored bookings for 15 min | same tolerance; 0 on clean validation |
| FlaggedShareOutOfRange | share flagged as likely cancellations outside 5% to 20% for 30 min | half to double the clean rate: 9.9% on validation (8.4% to 10.7% by month) |
| PredictLatencyHigh | p95 latency of `/predict` above 0.5 s for 10 min | a starting value, not measured yet |
| PredictionLogWriteErrors | any scored booking not written to the prediction log, for 1 min | critical: the batch checks read the log, so lost lines go unmonitored. Tested with the log made read-only: the API kept answering and counted every lost line |

Rejections are counted per request, not per booking, so one bad row rejects a whole batch. A per-booking
rejection count would be a useful extra metric in the API.

On the test-split run (2026-12-06, screenshots `docs/screenshots/test_run_*.png`), FlaggedShareOutOfRange
fired (23.0% over the hour, all batches; the clean batch alone flagged 21.3%), and the rejection and
unseen-category alerts stayed pending because the run was shorter than their `for:`. Details:
`docs/stress_test.md`, "Live monitoring during the run".

## Running it

The `prometheus` and `grafana` services are in `docker-compose.yml`. After the API is up:

```bash
docker compose up -d prometheus grafana
```

Grafana at http://localhost:3000 (folder "Hotel cancellation", no login needed to view; admin/admin to
edit), Prometheus targets at http://localhost:9090/targets (the `api` job should be UP) and alerts at
http://localhost:9090/alerts. Prometheus does not wait for the API, so a stopped API shows as `ApiDown`.
