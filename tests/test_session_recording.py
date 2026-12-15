"""Session-level tests: the recorded step adapter and the length warning
(tasks 3.4, 5.1, 5.2; specs/experiment-tracking + stepwise-training)."""

import warnings

import numpy as np
import pytest
from lightgbm import LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template import promotion, tracking
from hpo_template.search import CVSearch, HoldoutSearch
from hpo_template.stepwise import StepwisePipeline
from tests.conftest import make_tiny_xy
from tests.test_step_adapters import ToyStepRegressor


def lgbm_pipeline(**kw):
    kw.setdefault("n_estimators", 15)
    kw.setdefault("n_jobs", 1)
    kw.setdefault("min_child_samples", 1)
    kw.setdefault("verbosity", -1)
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(**kw)),
    ])


def holdout(tmp_path, **kw):
    params = dict(
        estimator=lgbm_pipeline(),
        param_distributions={
            "model__learning_rate": FloatDistribution(0.01, 0.3, log=True),
        },
        validation=0.25,
        scoring="neg_root_mean_squared_error",
        n_trials=1,
        max_iter=15,
        grace_period=5,
        reduction_factor=2,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="session_recording",
    )
    params.update(kw)
    return HoldoutSearch(**params)


# --- 5.1 the recorded step adapter --------------------------------------------------


@pytest.mark.usefixtures("in_process_tuning")
def test_stepwise_session_records_the_step_adapter(tmp_path):
    search = holdout(tmp_path).fit(*make_tiny_xy())
    run = search._client.get_run(search.parent_run_id_)
    assert run.data.tags[tracking.STEP_ADAPTER_TAG] == "lightgbm"


@pytest.mark.usefixtures("in_process_tuning")
def test_pruning_disabled_session_records_no_step_adapter(tmp_path):
    search = holdout(tmp_path, enable_pruning=False).fit(*make_tiny_xy())
    run = search._client.get_run(search.parent_run_id_)
    assert tracking.STEP_ADAPTER_TAG not in run.data.tags


@pytest.mark.usefixtures("in_process_tuning")
def test_cv_session_records_no_step_adapter(tmp_path):
    search = CVSearch(
        estimator=Pipeline([("model", LGBMRegressor(n_estimators=5,
                                                    verbosity=-1))]),
        param_distributions={},
        cv=3,
        n_trials=1,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="session_recording",
    ).fit(*make_tiny_xy())
    run = search._client.get_run(search.parent_run_id_)
    assert tracking.STEP_ADAPTER_TAG not in run.data.tags


# --- 5.2 the fixed-length-above-the-budget warning -----------------------------------


@pytest.mark.usefixtures("in_process_tuning")
def test_fixed_protocol_length_above_the_budget_warns_and_records(
        tmp_path, monkeypatch):
    """max_iter=30 with a protocol estimator declaring 50 steps: fit warns
    that training stops at 30 of the 50 steps, records the warning on the
    parent run, and the session runs."""
    # the in-process tuning double ships an LGBM-shaped config; this
    # session's search space is empty
    monkeypatch.setattr("tests.conftest.good_config", lambda: {})
    search = holdout(
        tmp_path,
        estimator=StepwisePipeline([
            ("model", ToyStepRegressor(max_steps=50)),
        ]),
        param_distributions={},
        max_iter=30,
    )
    with pytest.warns(UserWarning, match="training stops at 30 of the 50"):
        search.fit(*make_tiny_xy())
    run = search._client.get_run(search.parent_run_id_)
    assert "training stops at 30 of the 50" in run.data.tags[
        tracking.WARNING_TAG
    ]


@pytest.mark.usefixtures("in_process_tuning")
def test_fixed_boosting_length_above_the_budget_warns(tmp_path):
    search = holdout(tmp_path, estimator=lgbm_pipeline(n_estimators=60),
                     max_iter=15)
    with pytest.warns(UserWarning, match="training stops at 15 of the 60"):
        search.fit(*make_tiny_xy())


@pytest.mark.usefixtures("in_process_tuning")
def test_searched_length_above_the_budget_does_not_warn(tmp_path):
    """A searched model__n_estimators above max_iter is not a fixed length:
    no warning (design D8)."""
    search = holdout(
        tmp_path,
        param_distributions={
            "model__n_estimators": IntDistribution(low=40, high=80),
        },
        max_iter=15,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        search.fit(*make_tiny_xy())
    run = search._client.get_run(search.parent_run_id_)
    assert tracking.WARNING_TAG not in run.data.tags


@pytest.mark.usefixtures("in_process_tuning")
def test_fixed_length_within_the_budget_does_not_warn(tmp_path):
    search = holdout(tmp_path, estimator=lgbm_pipeline(n_estimators=10),
                     max_iter=15)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        search.fit(*make_tiny_xy())


# --- 3.4 a full XGBoost holdout session ----------------------------------------------


@pytest.mark.slow
def test_xgboost_holdout_session_prunes_and_promotes(tmp_path):
    pytest.importorskip("xgboost")
    from xgboost import XGBRegressor

    from tests.conftest import make_tiny_frame

    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X, y = df[["x1", "x2"]], df["y"]
    search = HoldoutSearch(
        estimator=StepwisePipeline([
            ("scale", StandardScaler()),
            ("model", XGBRegressor(n_estimators=40, n_jobs=1, verbosity=0)),
        ]),
        param_distributions={
            "model__learning_rate": FloatDistribution(0.01, 0.3, log=True),
        },
        validation=0.25,
        scoring="neg_root_mean_squared_error",
        n_trials=4,
        max_iter=20,
        grace_period=5,
        reduction_factor=2,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="xgb_session",
        model_name="xgb_champion",
        max_concurrent_trials=2,
    )
    search.fit(X, y)
    outcomes = list(search.cv_results_["outcome"])
    assert "completed" in outcomes
    for length in search.cv_results_["training_length"]:
        assert length is None or length <= 20
    assert search._best_training_length is not None
    booster = search.best_estimator_.named_steps["model"].get_booster()
    assert booster.num_boosted_rounds() == search._best_training_length
    # the parent run records the built-in XGBoost adapter (spec 5.1)
    run = search._client.get_run(search.parent_run_id_)
    assert run.data.tags[tracking.STEP_ADAPTER_TAG] == "xgboost"
    outcome = search.promote(X, y)
    assert outcome.decision == promotion.DECISION_FIRST
