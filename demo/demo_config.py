"""Demo configuration: Bike Sharing snapshots on the HoldoutSearch API.

The demo mirrors what a user would write: load a snapshot, split it with the
temporal split helper (one-month test window), mark the month before as the
single validation split (a ``PredefinedSplit`` passed as ``validation=``, so
pruning applies), and run ``HoldoutSearch`` sessions over a
``StepwisePipeline`` ending in LightGBM with negated RMSE as the scorer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import StandardScaler

from hpo_template import HoldoutSearch, StepwisePipeline, temporal_split
from demo import bike_snapshots as bikes

time_col = "month_index"
target_col = "cnt"
scoring = "neg_root_mean_squared_error"

experiment_name = "bike_sharing_demo"
model_name = "bike_sharing_champion"
promotion_margin = 0.0


def namespaced_names(namespace: str) -> tuple[str, str]:
    """The experiment and registered model names for one walkthrough run."""
    return f"bike_sharing_{namespace}", f"bike_sharing_champion_{namespace}"

max_iter = 200  # ASHA's step budget; never changes estimator parameters
grace_period = 10
reduction_factor = 3

param_distributions = {
    "model__learning_rate": FloatDistribution(low=0.01, high=0.3, log=True),
    "model__num_leaves": IntDistribution(low=8, high=128),
    "model__max_depth": IntDistribution(low=3, high=12),
    "model__min_child_samples": IntDistribution(low=5, high=100),
    "model__reg_alpha": FloatDistribution(low=1e-8, high=10.0, log=True),
    "model__subsample": FloatDistribution(low=0.5, high=1.0),
}

param_defaults = {
    "model__learning_rate": 0.05,
    "model__num_leaves": 31,
    "model__max_depth": 6,
    "model__min_child_samples": 20,
    "model__reg_alpha": 1e-3,
    "model__subsample": 0.9,
}


def make_estimator() -> StepwisePipeline:
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(
            n_estimators=max_iter,
            early_stopping_rounds=50,
            bagging_freq=1,
            verbosity=-1,
        )),
    ])


@dataclass
class SessionData:
    X_fit: object
    y_fit: object
    X_test: object
    y_test: object
    validation: PredefinedSplit


def load_session_data(
    k: int,
    data_home: Path | None = None,
    sliding_window_months: int | None = None,
) -> SessionData:
    """Snapshot ``k`` split into fit rows (with a validation month) and test.

    The most recent month is the test set; the month before it is the single
    validation split, so pruning (on by default) applies. The optional
    sliding window keeps only the most recent months before splitting.
    """
    snap = bikes.load_snapshot(k, data_home)
    if sliding_window_months:
        snap = bikes.make_sliding_window_hook(sliding_window_months)(snap)
    earlier, recent = temporal_split(snap, time_col, 1)
    val_month = earlier[time_col].max()
    fold = np.where(earlier[time_col] == val_month, 0, -1)
    features = [c for c in bikes.FEATURE_COLUMNS if c != time_col]
    return SessionData(
        X_fit=earlier[features].reset_index(drop=True),
        y_fit=earlier[target_col].reset_index(drop=True),
        X_test=recent[features].reset_index(drop=True),
        y_test=recent[target_col].reset_index(drop=True),
        validation=PredefinedSplit(fold),
    )


def make_search(
    k: int,
    tracking_uri: str,
    *,
    mode: str = "fresh",
    parents: tuple | list = (),
    n_seeds: int = 3,
    n_startup_trials: int = 2,
    n_trials: int = 10,
    gamma: float = 0.8,
    seed: int = 0,
    data_home: Path | None = None,
    sliding_window_months: int | None = None,
    step_budget: int = max_iter,
    experiment: str | None = None,
    model: str | None = None,
    max_concurrent_trials: int | None = None,
    cpus_per_trial: int | None = None,
) -> tuple[HoldoutSearch, SessionData]:
    data = load_session_data(k, data_home, sliding_window_months)
    concurrency: dict = {}
    if max_concurrent_trials is not None:
        concurrency["max_concurrent_trials"] = max_concurrent_trials
    if cpus_per_trial is not None:
        concurrency["resources_per_trial"] = {"cpu": cpus_per_trial}
    search = HoldoutSearch(
        make_estimator(),
        dict(param_distributions),
        validation=data.validation,
        scoring=scoring,
        n_trials=n_trials,
        max_iter=step_budget,
        grace_period=min(grace_period, step_budget),
        reduction_factor=reduction_factor,
        mode=mode,
        parents=parents,
        n_seeds=n_seeds,
        n_startup_trials=n_startup_trials,
        gamma=gamma,
        param_defaults=dict(param_defaults),
        tracking_uri=tracking_uri,
        experiment_name=experiment or experiment_name,
        model_name=model or model_name,
        promotion_margin=promotion_margin,
        data_label=f"snapshot-{k}",
        random_state=seed,
        **concurrency,
    )
    return search, data
