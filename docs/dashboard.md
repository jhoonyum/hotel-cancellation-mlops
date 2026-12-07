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

## Running it

The compose services are not in this change; they belong with the deployment (`docker-compose.yml`).
A suggestion for those services:

```yaml
  prometheus:
    image: prom/prometheus:v3.5.0
    volumes:
      - ./docker/prometheus:/etc/prometheus:ro
    ports: ["9090:9090"]
    depends_on: [api]

  grafana:
    image: grafana/grafana:12.1.0
    volumes:
      - ./docker/grafana/provisioning:/etc/grafana/provisioning:ro
      - ./docker/grafana/dashboards:/var/lib/grafana/dashboards:ro
    ports: ["3000:3000"]
    depends_on: [prometheus]
```

Once they run: Grafana at http://localhost:3000 (folder "Hotel cancellation"), alerts at
http://localhost:9090/alerts. Not tried yet: neither Docker nor Prometheus was available where these files
were written. The image versions above need checking before use.
