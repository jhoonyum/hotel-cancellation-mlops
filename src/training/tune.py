"""Tune the gradient-boosting model with Optuna; every trial is an MLflow run.

The search changes only the classifier's settings inside make_model(DEFAULT_FEATURES, "hgb"):
the preprocessing and the pipeline's structure stay the same, so the input schema, serving and
the API's monitoring (which reads the fitted encoder) work unchanged, and a winner is a minor
version (T-09).

Objective: validation PR-AUC. It does not depend on a threshold, so the search does not chase
the noise of a cost measured at a threshold chosen on the same rows. The registry still decides
by validation cost at r = 2 (registry.py): the tuned model becomes champion only if it is
cheaper than the current one.

MLflow layout, in the hotel-cancellation experiment:
    tune_hgb       parent run: search settings, best trial, Optuna's history and
                   parameter-importance plots
      trial-000..  one child run per trial: its settings and validation metrics (no model saved)
    hgb_tuned      the best settings refit on train and logged like a baseline (model, metrics,
                   charts): the candidate the registry compares

The best trial's validation scores are optimistic, since the search picked it on these rows;
the production check on the test split gives the honest number.
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.visualization.matplotlib import (
    plot_optimization_history,
    plot_param_importances,
)
from sklearn.pipeline import Pipeline

from src.data.columns import DEFAULT_FEATURES, TARGET
from src.training.evaluate import evaluate
from src.training.models import make_model
from src.training.train import (
    COST_RATIO,
    EXPERIMENT,
    _experiment_id,
    split_design,
    train_all,
)

N_TRIALS = 30
SEED = 0  # same seed and data on the same machine: same trials, same winner (README)


def suggest_params(trial: optuna.Trial) -> dict:
    """The search space: HistGradientBoostingClassifier settings only."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 100, 800, step=50),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 200, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
    }


def tuned_model(params: dict) -> Pipeline:
    """The default recipe with the classifier settings replaced."""
    return make_model(DEFAULT_FEATURES, "hgb").set_params(
        **{f"clf__{k}": v for k, v in params.items()}
    )


def _log_study_plots(study: optuna.Study) -> None:
    """Optuna's history and parameter-importance plots, on the active MLflow run."""
    plt.switch_backend("Agg")  # Optuna's plots use pyplot; the pipeline never opens a window
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Optuna marks its matplotlib plots experimental
        for plot, name in ((plot_optimization_history, "optuna_history.png"),
                           (plot_param_importances, "optuna_param_importances.png")):
            fig = plot(study).figure
            mlflow.log_figure(fig, name)
            plt.close(fig)


def tune(
    design: pd.DataFrame,
    tracking_uri: str,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
    artifact_location: str | None = None,
    tags: dict[str, str] | None = None,
    r: float = COST_RATIO,
) -> dict:
    """Search, then refit and log the best settings as `hgb_tuned`. Returns its result dict
    (the same shape as one entry of `train_all`, plus `params`)."""
    train, val = split_design(design)
    x_tr, y_tr = train[DEFAULT_FEATURES], train[TARGET].to_numpy()
    x_va, y_va = val[DEFAULT_FEATURES], val[TARGET].to_numpy()

    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = _experiment_id(EXPERIMENT, artifact_location)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name="tune_hgb", direction="maximize", sampler=TPESampler(seed=seed)
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        model = tuned_model(params).fit(x_tr, y_tr)
        metrics = evaluate(y_va, model.predict_proba(x_va)[:, 1], r)
        name = f"trial-{trial.number:03d}"
        with mlflow.start_run(experiment_id=experiment_id, run_name=name, nested=True):
            mlflow.set_tags({**(tags or {}), "stage": "tuning-trial"})
            mlflow.log_params(params)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items() if v is not None})
        return metrics["pr_auc"]

    with mlflow.start_run(experiment_id=experiment_id, run_name="tune_hgb") as parent:
        mlflow.set_tags({**(tags or {}), "stage": "tuning"})
        mlflow.log_params({"n_trials": n_trials, "seed": seed, "sampler": "TPE",
                           "objective": "val_pr_auc", "feature_set": "DEFAULT_FEATURES"})
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_pr_auc", study.best_value)
        mlflow.set_tag("best_trial", f"trial-{study.best_trial.number:03d}")
        _log_study_plots(study)

    (result,) = train_all(
        design,
        tracking_uri,
        artifact_location,
        tags={**(tags or {}), "tuning_run_id": parent.info.run_id},
        r=r,
        models={"hgb_tuned": tuned_model(study.best_params)},
        stage="tuned",
        charts=True,
    )
    return {**result, "params": study.best_params}
