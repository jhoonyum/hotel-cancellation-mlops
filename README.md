# hotel-cancellation-mlops

Predict whether a hotel booking will be canceled, and build the MLOps system around the model:
automated training pipeline, experiment tracking and model registry, containerized prediction API,
and drift monitoring. Course project for UChicago MS-ADS, ADSP 32021 (Machine Learning Operations
and Inference Engineering), Autumn 2026.

**Data:** Hotel Booking Demand datasets (Antonio, de Almeida, Nunes 2019, *Data in Brief* 22, 41-49,
https://doi.org/10.1016/j.dib.2018.11.126), in the combined TidyTuesday 2020-02-11 version: 119,390 bookings
from two Portuguese hotels, arrivals 2015-07-01 to 2017-08-31. Target: `is_canceled`.

## Status

| Stage | State |
|---|---|
| Data ingestion (verified download) and time-based split with an isolated test set | done |
| EDA (train and validation only), column timing audit, clean-data drift check | done, see [`docs/eda_findings.md`](docs/eda_findings.md) |
| Experiment tracking (MLflow): baselines and an Optuna search on validation, charts on the tuned run | done, see Training pipeline |
| Model registry: `hotel-cancellation-model`, `champion` alias, semver tags | done: v1.0.0 = untuned gradient boosting (cost 255.5), v1.1.0 = tuned (cost 248.4, threshold 0.74), the frozen champion (registry version 2) |
| Orchestration (Prefect): one flow from the raw file to the registry, with data checks | done, see Training pipeline |
| Prediction API (FastAPI): `/health`, `/predict`, `/predict_batch`, `/metrics` | done, runs locally and in Docker (see Run with Docker) |
| Monitoring and drift simulation | done: drift report and input quality checks with alerts calibrated on clean data, Prometheus and Grafana, baseline validation and stress test on the test split through the deployed API, see [`docs/drift_monitoring.md`](docs/drift_monitoring.md), [`docs/stress_test.md`](docs/stress_test.md) and [`docs/dashboard.md`](docs/dashboard.md) |

Requirement-by-requirement status against the syllabus: [`docs/syllabus_checklist.md`](docs/syllabus_checklist.md).

Demo video of steps 7 and 9 (2 minutes, no audio): [`docs/demo/demo_steps_7_9.mp4`](docs/demo/demo_steps_7_9.mp4). The clean test split, then 15 corrupted versions of it, sent through the deployed API on the docker compose stack with the frozen champion v1.1.0; Grafana and Prometheus react, and the clean batch is scored against its true labels (cost 318.0 per 1,000 bookings, PR-AUC 0.771).

Stage 1 decisions for training, in [`docs/stage1_decisions.md`](docs/stage1_decisions.md): score active
bookings before arrival, `DEFAULT_FEATURES` (`STRICT` without `deposit_type`, 18 columns),
false-positive cost twice a false negative, decision threshold chosen on validation (0.77 for the untuned
model, which cuts the cost of doing nothing by 23%).

Main EDA results (details and caveats in the findings document):

- Cancellation rate 35.8% on train + validation; non-refundable bookings are canceled 99.2% of the time.
- Some columns may only be known at or after check-in (`country`, `required_car_parking_spaces`,
  `assigned_room_type`, `booking_changes`). Removing country, parking and year costs about 0.04 PR-AUC
  with an untuned gradient-boosting model, so reported scores depend on this choice.
- Evidently's default drift settings flag 39% to 50% of columns on clean validation data, so a "30% of
  columns drifted" alert would fire on clean traffic. Alert levels must be calibrated on clean runs.

## Quickstart

Requires Python 3.12 or newer.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.ingestion.download        # data/raw/hotels.csv, verified against a pinned SHA-256
python -m src.data.make_splits          # train / val / holdout test by arrival date
python -m src.data.make_splits --check  # recompute and compare with docs/split_manifest.json
python -m src.eda.run_eda               # docs/eda_results.json and docs/figures/ (about 45 s)
python -m src.eda.decision_analysis     # docs/decision_results.json and fig7 (about 15 s)
python -m src.training.train           # baselines, one MLflow run each (mlflow.db, mlruns/)
python -m src.training.train --register  # ... and make the best run champion if it beats the current one
uvicorn src.serving.app:app --port 8000  # serve the champion; try it at http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db  # compare runs at http://127.0.0.1:5000
python -m src.monitoring.calibrate     # docs/drift_calibration.json (about 2.5 min)
python -m src.monitoring.simulate      # docs/stress_test_results.json and fig8 (about 1 min)
python -m src.monitoring.production --api http://127.0.0.1:8000  # the same, through the running API (validation)
# Test split, once, with the frozen champion (needs the API from Run with Docker and its log):
# python -m src.monitoring.production --api http://127.0.0.1:8000 --tracking-uri http://127.0.0.1:5000 \
#     --log logs/predictions.jsonl --split test --confirm-holdout
# Results: docs/production_check_test.json, docs/production_performance_test.json, docs/stress_test.md
pytest -q && ruff check .
```

Split (by arrival date): train up to 2016-12-31, validation 2017-01-01 to 2017-03-31, test 2017-04-01
onward. The test file is written to `data/holdout/` and no code reads it before production validation.
`data/` is not committed.

## Training pipeline (Prefect)

One command takes a fresh clone from the raw file to a registered champion:

```bash
python -m flows.training_flow --register          # add --tracking-uri http://localhost:5000 for the Docker server
python -m flows.training_flow --tune --register   # ... with the Optuna tuning step (30 trials, about 2 min)
```

The flow runs six steps, each a Prefect task: download the raw file (verified by SHA-256, retried on
network errors), rebuild the split and compare it with `docs/split_manifest.json`, check the data, train
the baselines (one MLflow run each), pick the lowest validation cost, and register it if it beats the
current champion. The data check stops the run on a schema problem (missing column, non-numeric value,
target not 0/1) and counts, but keeps, suspicious rows such as a negative price or a booking with no
guests (`docs/eda_findings.md`, section 2). The counts are attached to the flow run and tagged on every
MLflow run, together with the Prefect flow run id.

With `--tune`, an Optuna search with a fixed seed tries 30 settings of
the gradient-boosting classifier, each trial a child MLflow run under one `tune_hgb` run, and maximizes
validation PR-AUC. The best settings are refit as one more candidate, `hgb_tuned`, logged with four charts
(precision-recall curve, cost by threshold, confusion matrix, permutation importance). Only the classifier's
settings change, so the input schema and the API stay the same and a winner is a minor version. Selection
and registration still use validation cost at r = 2: the tuned model costs 248.4 per 1,000 bookings
against 255.5 for the untuned one and is registered as v1.1.0. Both numbers are measured on the validation
rows used to choose the model, so they are optimistic; the test split gives the honest number.

The seed makes a rerun on the same machine pick the same settings, but not a run on another machine:
floating-point and threading differences in the boosting fits change the search path (on a 2-core Linux
machine the tuned model had threshold 0.76 and cost 250.3). The reference champion for the production
check is therefore one registered v1.1.0 (threshold 0.74, cost 248.4), not a rerun.

To watch runs in the Prefect UI, start `prefect server start` in another terminal and
`export PREFECT_API_URL=http://127.0.0.1:4200/api` before running the flow (UI at http://127.0.0.1:4200).
Without a server, Prefect starts a temporary one for the run. Screenshots of runs, MLflow and the
registry are in [`docs/screenshots/`](docs/screenshots/).

## Run with Docker

Requires Docker with Compose v2 (for example Docker Desktop). The MLflow server (tracking and model
registry) and the API run in containers; the training flow runs on your machine and registers its
champion into the server.

```bash
docker compose up -d mlflow       # MLflow server and registry, UI at http://localhost:5000
python -m flows.training_flow --register --tracking-uri http://localhost:5000         # v1.0.0: untuned
python -m flows.training_flow --tune --register --tracking-uri http://localhost:5000  # v1.1.0: tuned
mkdir -p logs && chmod 777 logs    # prediction log folder, writable by the container (needed on Linux)
docker compose up -d --build api  # the API, docs at http://localhost:8000/docs
curl http://localhost:8000/health
docker compose up -d prometheus grafana  # live monitoring, see below
docker compose down               # stop; the registry stays in the mlflow-data volume (down -v deletes it)
```

On an empty registry the first winner becomes v1.0.0, so the two training runs rebuild the same version
history (v1.0.0 untuned, v1.1.0 tuned); the tuned settings can differ slightly between machines (see
Training pipeline). The API loads the champion when it starts and refuses to start
while the registry has none (`docker compose logs api` shows why). After registering a new champion, run
`docker compose restart api`.
The API appends every scored booking to `logs/predictions.jsonl` on your machine (a bind mount) and
serves Prometheus metrics at http://localhost:8000/metrics. The container runs as an unprivileged user,
so on Linux the `logs/` folder must exist and be writable before the API starts; otherwise the API
refuses to start and `docker compose logs api` says so.
The server's registry is separate from the local `mlflow.db` used by the Quickstart commands.

Live monitoring: Prometheus scrapes `/metrics` every 15 seconds and evaluates the alert rules in
`docker/prometheus/alerts.yml` (alerts at http://localhost:9090/alerts). Grafana shows the dashboard at
http://localhost:3000 in the folder "Hotel cancellation", without a login. What each panel and alert
means: [`docs/dashboard.md`](docs/dashboard.md).

## Repository layout

```
src/ingestion/   download.py          verified download of the raw CSV
src/data/        columns.py           column groups and feature sets
                 splits.py            time-based split, design-data loader (train + val only)
                 make_splits.py       writes the split files and docs/split_manifest.json
                 validation.py        data checks before training: schema (stops) and quality counts
src/eda/         run_eda.py           EDA, drift check, exploratory baselines, figures
                 decision_analysis.py cost ratio and threshold evidence for the stage 1 decisions
src/training/    models.py            model recipes: one sklearn Pipeline (preprocessing + model)
                 evaluate.py          cost at r = 2, cost-minimizing threshold, validation metrics
                 train.py             trains the baselines and logs each run to MLflow
                 registry.py          champion-challenger registration, semver, load_champion()
                 tune.py              Optuna search on gradient boosting, every trial an MLflow run
                 charts.py            validation charts logged with a candidate (PR curve, cost, ...)
src/serving/     app.py               FastAPI app serving the champion (threshold from the registry)
                 schemas.py           request/response shapes; what is rejected (422) and what is scored
src/monitoring/  drift.py             Evidently drift report on the model inputs, calibrated alert
                 quality.py           input checks against a train profile (schema, ranges, categories)
                 monitor.py           one batch check: quality first, then drift
                 calibrate.py         picks every alert level on clean validation data
                 corruptions.py       corruption scenarios for the stress test
                 simulate.py          stress test dry run on validation data
                 production.py        sends batches through the API and monitors what it scored
                 performance.py       test-split cost, precision and recall from the API's prediction log
flows/           training_flow.py     Prefect flow: download, split check, data checks, train, select, register
docker/          Dockerfile           image for the prediction API (the model is loaded from MLflow at startup)
                 prometheus/          scrape config and alert rules on the API's metrics
                 grafana/             dashboard and provisioning (docs/dashboard.md)
docker-compose.yml                    MLflow server, API, Prometheus and Grafana on one network (see Run with Docker)
tests/                                pytest suite
docs/                                 findings, checklist, split manifest, figures
.github/workflows/ci.yml              ruff and pytest on Python 3.12; builds the API image
```

## Team and contributions

| Member | GitHub | Role | Responsibilities |
|---|---|---|---|
| Hoon | jhoonyum | Data, evaluation design and baselines (stage 1) | Verified ingestion, time-based split and test isolation, EDA, leakage audit and feature set, metric, cost ratio and threshold, CI (#1, #2, #4); metric series fixes (#17, #18); reviews of #5–#22 |
| Abdul | AbdulAlbaqami | Pipeline, tracking and serving (stages 2–3) | MLflow tracking, model registry with semver, Prefect flow, Optuna tuning, FastAPI service, Docker and compose (#5–#8, #11, #12); test-split run and performance from the prediction log (#19, #21) |
| Szuyu | sppoee | Deployment and DevOps | Prediction log and Prometheus `/metrics` (#10), Prometheus and Grafana in compose with alert rules (#16) |
| Shenna (Xunan) Lu | shennalu627 | Monitoring and drift | Evidently drift report and calibration (#9), input quality checks, severe drift rule and stress test (#14), production check through the API (#15), baseline validation and stage 5 on the test split (#22); prediction-log byte ranges per batch (#20, open); first Grafana dashboard draft |

All four: slides, final presentation, pull request reviews.

The syllabus asks every member to state their own engineering contribution in the presentation.

## AI assistance

Code, documentation and analysis in this repository were produced with the assistance of Claude
(Anthropic), models Claude Opus 5.5 (`claude-opus-5-5`) and Claude Sonnet 5.5 (`claude-sonnet-5-5`), through
Claude Code. Commits made with it carry a `Co-Authored-By` trailer naming the model.

## References

- Antonio, N., de Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41-49.
  https://doi.org/10.1016/j.dib.2018.11.126
- TidyTuesday (2020-02-11). Hotel bookings data, cleaned by Thomas Mock and Antoine Bichat.
  https://github.com/rfordatascience/tidytuesday
