"""Training pipeline as a Prefect flow: from the raw file to a registered champion.

    1 ingest     download the raw CSV, verified against its pinned SHA-256 (skipped if present);
                 retried twice, since it is the only step that uses the network
    2 split      rebuild the time-based split and compare it with docs/split_manifest.json;
                 stop if anything differs (different data, or different split code)
    3 validate   schema check on train + validation (stops the flow) and data-quality counts
                 (logged; rows are kept)
    4 train      fit the baselines on train, score them on validation, one MLflow run each
      tune       (only with --tune) Optuna search on gradient boosting, every trial an MLflow
                 run; the best settings become one more candidate, `hgb_tuned` (tune.py)
    5 select     the candidate with the lowest validation cost
    6 register   champion-challenger promotion into the registry (only with --register)

Each step is a Prefect task, so every run records the state, logs and duration of each step.
The quality counts and the candidates' metrics are attached to the flow run as tables, and
every MLflow run is tagged with the Prefect flow run id.

Usage, from the repo root:
    python -m flows.training_flow                       # tracks to ./mlflow.db, registers nothing
    python -m flows.training_flow --register --tracking-uri http://localhost:5000
    python -m flows.training_flow --tune --register     # ... with the tuning step (30 trials)
    prefect server start     # optional, in another terminal: UI at http://127.0.0.1:4200
                             # (then export PREFECT_API_URL=http://127.0.0.1:4200/api)
Without a server, Prefect starts a temporary local one for the run.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_table_artifact
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run

from src.data.make_splits import MANIFEST_PATH, build
from src.data.splits import load_design_data
from src.data.validation import check_schema, quality_counts
from src.ingestion.download import download
from src.training.registry import (
    BUMPS,
    CHAMPION,
    MODEL_NAME,
    promote_if_better,
    select_best,
)
from src.training.train import (
    DEFAULT_ARTIFACT_LOCATION,
    DEFAULT_TRACKING_URI,
    lineage,
    train_all,
)
from src.training.tune import N_TRIALS, tune

# Tasks pass DataFrames and model results to each other in memory. NO_CACHE: never reuse an
# earlier run's result (and do not hash a 91,531-row DataFrame to look one up).


@task(retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def ingest() -> str:
    path = download()
    get_run_logger().info("raw file verified: %s", path)
    return str(path)


@task(cache_policy=NO_CACHE)
def split() -> dict:
    manifest = build()
    if manifest != json.loads(MANIFEST_PATH.read_text()):
        raise ValueError(
            "the rebuilt split differs from docs/split_manifest.json: the data or the split "
            "code changed. Regenerate the manifest only on purpose (python -m src.data.make_splits)."
        )
    rows = {name: manifest[name]["rows"] for name in ("train", "val", "test")}
    get_run_logger().info("split matches the manifest: %s", rows)
    return rows


@task(cache_policy=NO_CACHE)
def validate() -> tuple[pd.DataFrame, dict[str, int]]:
    design = load_design_data()
    check_schema(design)
    counts = quality_counts(design)
    create_table_artifact(
        [{"check": name, "rows": n} for name, n in counts.items()],
        key="data-quality",
        description="Train + validation rows flagged by each quality check (rows are kept).",
    )
    get_run_logger().info("schema OK; quality counts: %s", counts)
    return design, counts


def _artifact_location(tracking_uri: str) -> str | None:
    return DEFAULT_ARTIFACT_LOCATION if tracking_uri == DEFAULT_TRACKING_URI else None


@task(cache_policy=NO_CACHE)
def train(design: pd.DataFrame, tracking_uri: str, tags: dict[str, str]) -> list[dict]:
    return train_all(design, tracking_uri, _artifact_location(tracking_uri), tags=tags)


@task(name="tune", cache_policy=NO_CACHE)
def tune_model(
    design: pd.DataFrame, tracking_uri: str, tags: dict[str, str], n_trials: int
) -> dict:
    result = tune(design, tracking_uri, n_trials, artifact_location=_artifact_location(tracking_uri),
                  tags=tags)
    get_run_logger().info("best settings after %d trials: %s", n_trials, result["params"])
    return result


@task(cache_policy=NO_CACHE)
def select(results: list[dict]) -> dict:
    create_table_artifact(
        [
            {
                "candidate": r["candidate"],
                "val_pr_auc": round(r["pr_auc"], 4),
                "threshold": r["threshold"],
                "val_cost_per_1000": r["cost_per_1000"],
                "precision": r["precision"],
                "recall": r["recall"],
            }
            for r in results
        ],
        key="candidates",
        description="Validation metrics; cost per 1,000 bookings at r = 2 (lower is better).",
    )
    best = select_best(results)
    get_run_logger().info(
        "best candidate: %s (validation cost %s)", best["candidate"], best["cost_per_1000"]
    )
    return best


@task(cache_policy=NO_CACHE)
def register(best: dict, tracking_uri: str, bump: str) -> str | None:
    version = promote_if_better(best, tracking_uri, bump=bump)
    logger = get_run_logger()
    if version is None:
        logger.info("%s does not beat the current %s; registry unchanged", best["candidate"], CHAMPION)
        return None
    semver = version.tags["semver"]
    logger.info("registered %s version %s (semver %s) as %s",
                MODEL_NAME, version.version, semver, CHAMPION)
    return semver


@flow(name="training-pipeline", log_prints=True)
def training_flow(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    register_model: bool = False,
    bump: str = "minor",
    tune: bool = False,
    n_trials: int = N_TRIALS,
) -> dict:
    """Raw data to (optionally) a new champion. Returns a short summary of the run."""
    if bump not in BUMPS:
        raise ValueError(f"bump must be one of {BUMPS}, got {bump!r}")
    ingest()
    rows = split()
    design, counts = validate()
    tags = {
        **lineage(),
        **{f"dq_{name}": str(n) for name, n in counts.items()},
        "prefect_flow_run_id": str(flow_run.id),
    }
    results = train(design, tracking_uri, tags)
    if tune:
        results = [*results, tune_model(design, tracking_uri, tags, n_trials)]
    best = select(results)
    semver = register(best, tracking_uri, bump) if register_model else None
    return {"rows": rows, "best": best["candidate"], "registered": semver}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument(
        "--register",
        action="store_true",
        help="register the best run as champion if it beats the current champion",
    )
    parser.add_argument(
        "--bump", choices=BUMPS, default="minor", help="semver part to raise when registering"
    )
    parser.add_argument("--tune", action="store_true", help="add the Optuna tuning step")
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="tuning trials")
    args = parser.parse_args()
    summary = training_flow(args.tracking_uri, register_model=args.register, bump=args.bump,
                            tune=args.tune, n_trials=args.trials)
    print(summary)


if __name__ == "__main__":
    main()
