"""Tuning (src/training/tune.py) on synthetic data: a few trials, a throwaway MLflow store."""

import mlflow
import pytest
from mlflow import MlflowClient

from src.data.columns import DEFAULT_FEATURES
from src.training.models import make_model
from src.training.tune import tune, tuned_model
from tests.synthetic import synthetic_design

TRIALS = 3
CHARTS = {"pr_curve.png", "cost_by_threshold.png", "confusion_matrix.png",
          "permutation_importance.png"}  # fmt: skip
PARAMS = {"learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
          "l2_regularization", "max_features"}  # fmt: skip


def run_tuning(root, **kwargs):
    uri = f"sqlite:///{root / 'mlflow.db'}"
    result = tune(synthetic_design(), uri, n_trials=TRIALS,
                  artifact_location=(root / "artifacts").as_uri(), **kwargs)
    return uri, result


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    """(tracking URI, result) of one tuning run."""
    return run_tuning(tmp_path_factory.mktemp("tune"), tags={"git_commit": "test"})


def artifacts(uri, run_id) -> set[str]:
    return {a.path for a in MlflowClient(uri).list_artifacts(run_id)}


def test_tuned_model_is_the_default_recipe_with_other_classifier_settings():
    params = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
              "min_samples_leaf": 20, "l2_regularization": 0.1, "max_features": 0.8}
    tuned, default = tuned_model(params), make_model(DEFAULT_FEATURES, "hgb")
    assert [name for name, _ in tuned.steps] == [name for name, _ in default.steps]
    assert repr(tuned.named_steps["pre"]) == repr(default.named_steps["pre"])  # same inputs
    settings = tuned.named_steps["clf"].get_params()
    assert {k: settings[k] for k in params} == params


def test_one_parent_run_with_a_child_run_per_trial(tuned):
    uri, _ = tuned
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["hotel-cancellation"])
    parent = runs[runs["tags.stage"] == "tuning"]
    trials = runs[runs["tags.stage"] == "tuning-trial"]
    assert len(parent) == 1 and len(trials) == TRIALS
    assert (trials["tags.mlflow.parentRunId"] == parent.iloc[0]["run_id"]).all()
    assert trials["params.learning_rate"].notna().all()
    assert {"optuna_history.png", "optuna_param_importances.png"} <= artifacts(
        uri, parent.iloc[0]["run_id"]
    )


def test_best_settings_become_a_charted_candidate_the_registry_can_compare(tuned):
    uri, result = tuned
    assert result["candidate"] == "hgb_tuned"
    assert set(result["params"]) == PARAMS
    assert {"cost_per_1000", "threshold", "pr_auc", "model_uri"} <= set(result)
    assert CHARTS <= artifacts(uri, result["run_id"])
    mlflow.set_tracking_uri(uri)  # MLflow 3 keeps the model as a logged model, not a run folder
    assert mlflow.sklearn.load_model(result["model_uri"]).named_steps["clf"].max_iter == (
        result["params"]["max_iter"]
    )

    run = MlflowClient(uri).get_run(result["run_id"])
    parent = MlflowClient(uri).get_run(run.data.tags["tuning_run_id"])
    assert run.data.tags["stage"] == "tuned"
    # The refit reproduces the best trial exactly (fixed random_state).
    assert result["pr_auc"] == pytest.approx(parent.data.metrics["best_val_pr_auc"], abs=1e-12)


def test_the_same_seed_finds_the_same_settings(tuned, tmp_path):
    _, first = tuned
    _, again = run_tuning(tmp_path)
    assert again["params"] == first["params"]
