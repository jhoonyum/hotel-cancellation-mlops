"""The Prefect training flow, run end to end on synthetic data.

Prefect's test harness gives the tests a temporary Prefect backend. The data steps are
replaced (no download, no data/ directory): the flow gets the synthetic design data and a
manifest that matches by construction. MLflow writes to a throwaway store in tmp_path.
"""

import json

import mlflow
import pytest
from prefect.testing.utilities import prefect_test_harness

import flows.training_flow as tf
from src.training.registry import MODEL_NAME
from tests.synthetic import synthetic_design

MANIFEST = {"train": {"rows": 300}, "val": {"rows": 100}, "test": {"rows": 0}}


@pytest.fixture(scope="module", autouse=True)
def prefect_backend():
    with prefect_test_harness():
        yield


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Replace the data steps with synthetic data; return a fresh MLflow tracking URI."""
    manifest = tmp_path / "split_manifest.json"
    manifest.write_text(json.dumps(MANIFEST))
    monkeypatch.setattr(tf, "download", lambda: tmp_path / "hotels.csv")
    monkeypatch.setattr(tf, "build", lambda: MANIFEST)
    monkeypatch.setattr(tf, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(tf, "load_design_data", synthetic_design)
    monkeypatch.setattr(tf, "lineage", lambda: {"git_commit": "test"})
    monkeypatch.chdir(tmp_path)  # MLflow's default artifact folder lands here, not in the repo
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def test_flow_registers_the_first_champion_and_an_identical_rerun_changes_nothing(offline):
    summary = tf.training_flow(offline, register_model=True)

    assert summary["registered"] == "1.0.0"
    assert summary["rows"] == {"train": 300, "val": 100, "test": 0}
    mlflow.set_tracking_uri(offline)
    runs = mlflow.search_runs(experiment_names=["hotel-cancellation"])
    assert len(runs) == 4  # one per baseline
    assert runs["tags.prefect_flow_run_id"].nunique() == 1  # all from this flow run
    assert (runs["tags.dq_rows"] == "400").all()

    # Same data, same models: the best run ties the champion, and ties do not win.
    assert tf.training_flow(offline, register_model=True)["registered"] is None
    versions = mlflow.MlflowClient(offline).search_model_versions(f"name='{MODEL_NAME}'")
    assert len(versions) == 1


def test_tuning_adds_a_candidate_next_to_the_baselines(offline):
    summary = tf.training_flow(offline, register_model=True, tune=True, n_trials=2)
    mlflow.set_tracking_uri(offline)
    runs = mlflow.search_runs(experiment_names=["hotel-cancellation"])
    candidates = set(runs["tags.candidate"].dropna())
    assert candidates == {"majority", "rule_lead_time", "logreg", "hgb_default", "hgb_tuned"}
    assert (runs["tags.stage"] == "tuning-trial").sum() == 2
    assert summary["registered"] == "1.0.0"  # fresh store: the best candidate is the first champion


def test_without_register_nothing_is_registered(offline):
    assert tf.training_flow(offline)["registered"] is None
    assert mlflow.MlflowClient(offline).search_registered_models() == []


def test_a_split_that_differs_from_the_manifest_stops_before_training(offline, monkeypatch):
    monkeypatch.setattr(tf, "build", lambda: {**MANIFEST, "test": {"rows": 1}})
    with pytest.raises(ValueError, match="split_manifest"):
        tf.training_flow(offline)
    mlflow.set_tracking_uri(offline)
    assert mlflow.get_experiment_by_name("hotel-cancellation") is None  # nothing was trained


def test_a_raw_file_that_fails_its_hash_stops_the_flow(offline, monkeypatch):
    def corrupt():
        raise ValueError("SHA-256 mismatch for hotels.csv")

    monkeypatch.setattr(tf, "download", corrupt)
    monkeypatch.setattr(tf, "ingest", tf.ingest.with_options(retries=0))  # fail fast in tests
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tf.training_flow(offline)
    mlflow.set_tracking_uri(offline)
    assert mlflow.get_experiment_by_name("hotel-cancellation") is None


def test_only_the_download_step_is_retried():
    assert tf.ingest.retries == 2
    others = (tf.split, tf.validate, tf.train, tf.tune_model, tf.select, tf.register)
    assert all(t.retries == 0 for t in others)
