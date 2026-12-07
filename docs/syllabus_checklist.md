# Syllabus checklist

Source: ADSP 32021 Machine Learning Operations and Inference Engineering, Autumn 2026 (Arnab Bose, Ph.D.),
sections "Final Project", "Technical Project Outline", "Deliverables" and the grading list.
Status key: **done** = in the repository and checked; **partial** = started, see note; **todo** = not started.

## 1. Rules and logistics

| Requirement (syllabus) | Status | Evidence / note |
|---|---|---|
| Python 3.12 or higher | done | `.python-version` 3.12; CI runs 3.12; all code was run on Python 3.12.3 |
| Team project; group size announced in class | done | Four members, one role each (README, "Team and contributions") |
| Topic selection and proposal (up to 300 words) due end of week 4 | done | Topic approved by the instructor (reported by Hoon, 2026-11-02) |
| Final presentation in week 10, 10 minutes, every member states their own engineering contribution | done | 20-slide deck with speaker notes; each member presents their own stage and states their contribution on the "Team contributions" slide |
| Clearly outline which member did which part | done | README team table: each member's role and what they built, with PR numbers; same on the "Team contributions" slide |
| Disclose AI tools used (product and version) | done | README, "AI assistance" |
| Repository "public/accessible" for the slides link | done | Repository is public |

## 2. Technical project outline (five stages)

| # | Requirement | Status | Evidence / note |
|---|---|---|---|
| 1a | Dataset with a clear target solving a specific problem | done | Hotel bookings, target `is_canceled`; `docs/eda_findings.md` |
| 1b | Evaluation metric aligned with the problem's constraints | done | PR-AUC for ranking; cost per 1,000 bookings at cost ratio r = 2 for the decision, threshold chosen on validation (`docs/stage1_decisions.md`) |
| 1c | Train/test split; test set isolated until production validation | done | `src/data/splits.py`, `make_splits.py`; test file in `data/holdout/`; `load_design_data` returns train and val only; split hashes in `docs/split_manifest.json`; tests in `tests/test_splits.py`. Disclosure about an earlier look at the test split: `docs/eda_findings.md`, section 0 |
| 1 | Baselines | done | Majority class (333.7), lead-time rule (316.5), logistic regression (265.1) and untuned gradient boosting (255.5, v1.0.0) are tracked MLflow runs on validation (#5); the untuned model is the baseline a champion must beat (`docs/stage1_decisions.md`, section 6) |
| 2a | Automated orchestrator for preprocessing and training | done | Prefect flow `flows/training_flow.py`: download, split check, data checks, optional tuning, train, select, register (#11); screenshots in `docs/screenshots/` |
| 2b | Experiment tracking and model logging (MLflow or similar), AutoML optional | done | MLflow runs with parameters, metrics, git commit, data hashes and the fitted pipeline (#5); Optuna search, 30 trials (#12); algorithm search on slide 9 (`docs/figures/fig9_algorithm_search.png`) |
| 2c | Finalized model in a registry with semantic versioning | done | MLflow Model Registry `hotel-cancellation-model`, `champion` alias, semver and threshold tags, champion-challenger promotion (#6). Frozen champion: registry version 2, v1.1.0, threshold 0.74 |
| 3a | Package the registered model and deploy (Docker with FastAPI, Flask or BentoML) | done | FastAPI service (#7) in Docker, MLflow server and API in docker compose (#8); Prometheus and Grafana added in #16 |
| 3b | Accept test inputs and return real-time predictions | done | `/predict` and `/predict_batch` return probability, label, threshold and model version; 12,828 validation bookings through the container match the model exactly (`docs/screenshots/api_*`) |
| 4a | Monitoring framework or dashboard for data and model performance | done | Offline Evidently drift report and input quality checks, alerts calibrated on clean validation data (`docs/drift_monitoring.md`, `docs/stress_test.md`); live Prometheus metrics (#10) with alert rules and a Grafana dashboard in docker compose (#16, `docs/dashboard.md`); model performance on the test split from the prediction log (#19, `docs/production_performance_test.json`) |
| 4b | Baseline validation: pass the clean test dataset through the deployed API and compare with the monitoring baseline | done | Run once on 2026-12-06 through the deployed API, frozen champion v1.1.0 (`docs/production_check_test.json`, #21): 0 rejected; 3 of 15 columns drift, and the severe rule fires on summer `adr` (0.754), as written down before the run (`docs/drift_monitoring.md`). Performance: cost 318.0 vs 411.5 for flagging nothing, PR-AUC 0.771 (#19). Live alert FlaggedShareOutOfRange fired (screenshots in `docs/screenshots/test_run_*`). Nothing retuned |
| 5 | Stress test: corrupt the test data (out-of-bounds values, swapped columns, schema changes), send it to the deployed model, document how monitoring alerts | done | 15 corruption scenarios sent through the deployed API on the test split (`docs/stress_test.md`, "On the test split"; `docs/production_check_test.json`): all 15 alert, 6 stopped by the API's schema, and each fires a rule the clean summer batch does not (quality, API rejections or the share rule). Dry run and API rehearsal on validation in the same document |

## 3. Deliverables

| Deliverable | Status | Evidence / note |
|---|---|---|
| GitHub: fully commented source code with check-in and PR logs | done | All work through feature branches and reviewed pull requests (#1–#22); CI runs ruff, pytest and the Docker build |
| GitHub: README explaining how to run and reproduce the whole pipeline locally | done | README: Quickstart (local) and Run with Docker, from the raw download to the test-split production check |
| GitHub: dependency file (requirements.txt, environment.yaml or Dockerfile) | done | `requirements.txt`, `requirements-dev.txt`, `docker/Dockerfile`, `docker-compose.yml` |
| Slides (one per team): problem statement and EDA | done | Slides 2, 3, 5, 6 |
| Slides: evaluation metric justification | done | Slides 2 and 7 |
| Slides: system architecture diagram (training and deployment) | done | Slide 4 |
| Slides: experiment tracking dashboard showing algorithm selection | done | Slides 8, 9 and 10 (MLflow runs, algorithm search with Optuna, registry versions) |
| Slides: deployment and monitoring demo or screenshots | done | Slides 11, 12, 16 and 17 (API, alert rules, Grafana during the test run, demo video of steps 7 and 9: `docs/demo/demo_steps_7_9.mp4`) |
| Slides: drift analysis, visual evidence of monitoring reacting to corrupted data | done | Slides 13–17: test-split baseline, stress test table, live alerts and Grafana, demo video |
| Slides: visible link to the repository | done | Title, contributions and closing slides |

## 4. Grading list (each item 5 points)

| Item | Where it stands |
|---|---|
| a. Problem statement and system architecture | done: README, slides 2–4 |
| b. Data ingestion and baselines | done: verified download, time split with an isolated test set, four tracked baselines (#1, #4, #5) |
| c. Pipeline automation and experiment tracking | done: Prefect flow, MLflow tracking and registry, Optuna (#5, #6, #11, #12) |
| d. Containerization and deployment | done: FastAPI in Docker, docker compose with MLflow, Prometheus and Grafana (#7, #8, #16) |
| e. Monitoring and drift engineering | done: calibrated drift and quality alerts, prediction log and live metrics, baseline validation and stress test on the test split through the deployed API (#9, #10, #14–#22) |
| f. GitHub usage and repository structure | done: feature branches, reviewed pull requests, CI, tests, modular `src/` |
| g. Challenges and future work | done: slide 18; `docs/eda_findings.md` sections 8–9, `docs/stress_test.md` |
| h. Presentation and team collaboration | done: one deck, each member presents their stage; PR reviews across members |

## 5. Open decisions

1. ~~Agree the prediction time and the feature set.~~ Decided 2026-11-25 (`docs/stage1_decisions.md`).
2. ~~Agree the cost ratio behind the decision threshold.~~ Decided 2026-11-25: r = 2, threshold chosen on validation.
3. ~~Record the team roster and each member's part.~~ Roles recorded in the README team table.
4. ~~Decide repository visibility for submission.~~ The repository is public.
5. ~~Freeze one champion for the test split.~~ Registry version 2 (v1.1.0, threshold 0.74) on the team's server; the tuned model differs across machines (#12 review).
