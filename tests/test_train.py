"""Training pipeline tests on a small synthetic dataset: no network, no data/ directory.

The `tracked` fixture (tests/conftest.py) trains every candidate once into a temporary store.
"""

import mlflow
import numpy as np
import pytest

from src.data.columns import DEFAULT_FEATURES, TARGET
from src.training.train import EXPERIMENT, candidates, train_all
from tests.synthetic import synthetic_design


def test_one_tracked_run_per_candidate(tracked):
    uri, results = tracked
    client = mlflow.MlflowClient(uri)
    runs = client.search_runs([client.get_experiment_by_name(EXPERIMENT).experiment_id])
    assert {r.info.run_name for r in runs} == set(candidates()) == set(results)
    for run in runs:
        assert {"val_pr_auc", "val_cost_per_1000", "val_threshold", "val_brier"} <= set(
            run.data.metrics
        )
        assert run.data.params["feature_set"] == "DEFAULT_FEATURES"
        assert run.data.tags["git_commit"] == "test"  # lineage tags reach every run


def test_majority_baseline_equals_flagging_nothing(tracked):
    _, results = tracked
    val = synthetic_design().query("split == 'val'")
    m = results["majority"]
    assert m["pr_auc"] == pytest.approx(val[TARGET].mean())  # no-skill PR-AUC = base rate
    assert m["roc_auc"] == 0.5
    assert m["cost_per_1000"] == m["cost_per_1000_flag_nothing"]


@pytest.mark.parametrize("name", ["logreg", "hgb_default"])
def test_logged_model_scores_raw_rows_with_unseen_categories(tracked, name):
    """The logged artifact holds preprocessing + model: raw columns in, probabilities out."""
    _, results = tracked
    model = mlflow.sklearn.load_model(results[name]["model_uri"])
    rows = synthetic_design().query("split == 'val'")[DEFAULT_FEATURES].head(10).copy()
    rows["hotel"] = "never seen in training"
    p = model.predict_proba(rows)[:, 1]
    assert p.shape == (10,) and ((p >= 0) & (p <= 1)).all()


def test_results_carry_what_the_registry_needs(tracked):
    _, results = tracked
    for r in results.values():
        assert {"candidate", "run_id", "model_uri", "cost_ratio", "threshold"} <= set(r)
        assert r["cost_ratio"] == 2.0
        assert np.isfinite(r["cost_per_1000"])


def test_refuses_rows_from_the_holdout(tmp_path):
    design = synthetic_design()
    design.loc[:9, "split"] = "test"
    with pytest.raises(ValueError, match="train and val rows only"):
        train_all(design, f"sqlite:///{tmp_path / 'mlflow.db'}")
