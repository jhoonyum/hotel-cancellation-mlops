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
| Final presentation in week 10, 10 minutes, every member states their own engineering contribution | todo | Contributions table in the README must be filled in |
| Clearly outline which member did which part | partial | README team table: each member's role and what they built, with PR numbers; each member confirms their row |
| Disclose AI tools used (product and version) | done | README, "AI assistance" |
| Repository "public/accessible" for the slides link | done | Repository is public |

## 2. Technical project outline (five stages)

| # | Requirement | Status | Evidence / note |
|---|---|---|---|
| 1a | Dataset with a clear target solving a specific problem | done | Hotel bookings, target `is_canceled`; `docs/eda_findings.md` |
| 1b | Evaluation metric aligned with the problem's constraints | done | PR-AUC for ranking; cost per 1,000 bookings at cost ratio r = 2 for the decision, threshold chosen on validation (`docs/stage1_decisions.md`) |
| 1c | Train/test split; test set isolated until production validation | done | `src/data/splits.py`, `make_splits.py`; test file in `data/holdout/`; `load_design_data` returns train and val only; split hashes in `docs/split_manifest.json`; tests in `tests/test_splits.py`. Disclosure about an earlier look at the test split: `docs/eda_findings.md`, section 0 |
| 1 | Baselines | partial | Majority class, Non Refund rule and logistic regression are scored on validation; the untuned model on the default features (cost 255.5 per 1,000 at r = 2) is the baseline a champion must beat (`docs/stage1_decisions.md`, section 6). Tracked baseline runs come with stage 2 |
| 2a | Automated orchestrator for preprocessing and training | todo | Planned: Prefect |
| 2b | Experiment tracking and model logging (MLflow or similar), AutoML optional | todo | Planned: MLflow |
| 2c | Finalized model in a registry with semantic versioning | todo | Planned: MLflow Model Registry |
| 3a | Package the registered model and deploy (Docker with FastAPI, Flask or BentoML) | todo | Planned: FastAPI and Docker |
| 3b | Accept test inputs and return real-time predictions | todo | |
| 4a | Monitoring framework or dashboard for data and model performance | partial | Offline Evidently drift report on the model inputs (`src/monitoring/drift.py`) and input quality checks (`src/monitoring/quality.py`), with alerts calibrated on clean validation data: drift threshold 0.2, alert at 33% of columns or one column at 0.75, quality tolerance 0.2% of rows (`docs/drift_monitoring.md`, `docs/stress_test.md`). Model performance monitoring and a dashboard todo |
| 4b | Baseline validation: pass the clean test dataset through the deployed API and compare with the monitoring baseline | partial | `src/monitoring/production.py` sends a dataset through the API and monitors what it scored; rehearsed on validation (control silent, `docs/production_check_val.json`). The run on the test split waits for the final champion and the team's go-ahead |
| 5 | Stress test: corrupt the test data (out-of-bounds values, swapped columns, schema changes), send it to the deployed model, document how monitoring alerts | partial | Dry run on validation data: 15 corruption scenarios, all caught, clean control silent (`docs/stress_test.md`, `fig8`). Rehearsed through the deployed API on validation: all 15 alert, 6 of them stopped by the API's schema (`docs/production_check_val.json`). The run on the test split waits for the final champion and the team's go-ahead |

## 3. Deliverables

| Deliverable | Status | Evidence / note |
|---|---|---|
| GitHub: fully commented source code with check-in and PR logs | partial | Work goes through feature branches and pull requests; CI runs ruff and pytest |
| GitHub: README explaining how to run and reproduce the whole pipeline locally | partial | README covers the stages that exist (ingestion, splits, EDA, tests) |
| GitHub: dependency file (requirements.txt, environment.yaml or Dockerfile) | done | `requirements.txt`, `requirements-dev.txt`; Dockerfile arrives with stage 3 |
| Slides (one per team): problem statement and EDA | partial | Material ready: `docs/eda_findings.md` and `docs/figures/` |
| Slides: evaluation metric justification | partial | Material ready: `docs/stage1_decisions.md` and `fig7` |
| Slides: system architecture diagram (training and deployment) | todo | |
| Slides: experiment tracking dashboard showing algorithm selection | todo | |
| Slides: deployment and monitoring demo or screenshots | todo | |
| Slides: drift analysis, visual evidence of monitoring reacting to corrupted data | partial | `fig5` (clean-data baseline) and `fig8` (which rule fires on each corruption, validation dry run) |
| Slides: visible link to the repository | todo | Repository is public; add the link to the slides |

## 4. Grading list (each item 5 points)

| Item | Where it stands |
|---|---|
| a. Problem statement and system architecture | problem and EDA done; architecture diagram todo |
| b. Data ingestion and baselines | ingestion, isolated split and exploratory baselines done; formal tracked baselines todo |
| c. Pipeline automation and experiment tracking | todo |
| d. Containerization and deployment | todo |
| e. Monitoring and drift engineering | clean-data calibration, offline drift report, quality checks and stress test dry run done; serving-side monitoring and the run against the API todo |
| f. GitHub usage and repository structure | in progress: pull requests, CI, tests, modular `src/` |
| g. Challenges and future work | first list in `docs/eda_findings.md`, sections 8 and 9 (column timing, duplicates, alert calibration, label delay) |
| h. Presentation and team collaboration | todo |

## 5. Open decisions

1. ~~Agree the prediction time and the feature set.~~ Decided 2026-11-25 (`docs/stage1_decisions.md`).
2. ~~Agree the cost ratio behind the decision threshold.~~ Decided 2026-11-25: r = 2, threshold chosen on validation.
3. ~~Record the team roster and each member's part.~~ Roles recorded in the README team table.
4. ~~Decide repository visibility for submission.~~ The repository is public.
