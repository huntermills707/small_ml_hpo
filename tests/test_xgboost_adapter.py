"""Tests for the built-in XGBoost step adapter (tasks 3.1-3.4).

Skipped cleanly when the ``xgboost`` extra is not installed.
"""

import json
import os

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template.stepwise import StepwisePipeline, register_step_adapter
from hpo_template.testing import check_stepwise

from tests.test_stepwise import (
    collect_steps,
    make_clf_data,
    make_reg_data,
)

xgb = pytest.importorskip("xgboost")

from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

from hpo_template.stepwise import _XGBoostAdapter, _user_adapters  # noqa: E402


def xgb_reg_pipeline(n_estimators: int = 60, **kw) -> StepwisePipeline:
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", XGBRegressor(n_estimators=n_estimators, n_jobs=1,
                               verbosity=0, **kw)),
    ])


def xgb_clf_pipeline(n_estimators: int = 60, **kw) -> StepwisePipeline:
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", XGBClassifier(n_estimators=n_estimators, n_jobs=1,
                                verbosity=0, **kw)),
    ])


@pytest.fixture
def clean_registry():
    saved = list(_user_adapters)
    _user_adapters.clear()
    try:
        yield
    finally:
        _user_adapters[:] = saved


# --- matching and trial setup ----------------------------------------------------


def test_xgboost_adapter_matches_and_resolves_before_partial_fit():
    from hpo_template.stepwise import resolve_step_adapter

    adapter = resolve_step_adapter(XGBRegressor())
    assert adapter is not None and adapter.name == "xgboost"
    assert adapter.length_param == "n_estimators"


def test_xgboost_prepare_trial_resolves_only_unset_n_jobs():
    adapter = _XGBoostAdapter()
    unset = XGBRegressor()
    adapter.prepare_trial(unset, {"cpu": 2})
    assert unset.get_params()["n_jobs"] == 2
    explicit = XGBRegressor(n_jobs=1)
    adapter.prepare_trial(explicit, {"cpu": 2})
    assert explicit.get_params()["n_jobs"] == 1


def test_user_adapter_beats_builtin_xgboost(clean_registry):
    from hpo_template.stepwise import LoopStepAdapter, resolve_step_adapter

    class Mine(LoopStepAdapter):
        name = "mine"

        def matches(self, final):
            return isinstance(final, XGBRegressor)

        def step(self, final, Xt, y, *, first, classes):
            raise NotImplementedError

    register_step_adapter(Mine())
    assert resolve_step_adapter(XGBRegressor()).name == "mine"


# --- 3.2 rounds, early stopping, exact-length refit -------------------------------


def test_xgboost_rounds_match_full_fits():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = xgb_reg_pipeline()
    scorer = get_scorer("neg_root_mean_squared_error")
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=scorer,
                            max_steps=20, on_step=on_step)
    assert len(seen) == 20
    for step in (1, 5, 20):
        full = Pipeline(clone(pipe).steps)
        full.named_steps["model"].set_params(n_estimators=step)
        full.fit(X_tr, y_tr)
        expected = scorer(full, X_val, y_val)
        assert seen[step - 1][1] == pytest.approx(expected)
    assert result.steps == 20


def test_xgboost_step_budget_caps_training_without_touching_params():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = xgb_reg_pipeline(n_estimators=300)
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                            scorer=get_scorer("neg_root_mean_squared_error"),
                            max_steps=100, on_step=on_step)
    assert result.steps == 100
    assert len(seen) == 100
    assert pipe.named_steps["model"].get_params()["n_estimators"] == 300


def test_xgboost_early_stopping_uses_the_session_scorer_without_eval_set():
    """early_stopping_rounds 20 with no eval_set: the adapter suppresses
    XGBoost's own early stopping, applies patience to the scorer value,
    restores the setting, and leaves the parameters unchanged."""
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = xgb_reg_pipeline(n_estimators=200, early_stopping_rounds=20)
    calls = {"n": 0}

    def fake_scorer(est, X, y):
        calls["n"] += 1
        return -abs(calls["n"] - 35)  # best exactly at round 35

    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=fake_scorer,
                            max_steps=100, on_step=on_step)
    assert result.best_step == 35
    assert result.steps == 55
    assert seen[-1][0] == 55
    params = pipe.named_steps["model"].get_params()
    assert params["early_stopping_rounds"] == 20
    assert params["n_estimators"] == 200


def test_xgboost_declared_length_completes_below_the_budget():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = xgb_reg_pipeline(n_estimators=50)
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                            scorer=get_scorer("neg_root_mean_squared_error"),
                            max_steps=100, on_step=lambda *a: None)
    assert result.steps == 50


def test_xgboost_fit_with_length_trains_exactly_that_many_rounds():
    X_tr, _, y_tr, _ = make_reg_data()
    pipe = xgb_reg_pipeline(n_estimators=200, early_stopping_rounds=20)
    pipe.fit_with_length(X_tr, y_tr, 35)
    booster = pipe.named_steps["model"].get_booster()
    assert booster.num_boosted_rounds() == 35


def test_xgboost_users_own_callbacks_are_kept():
    from xgboost.callback import TrainingCallback

    X_tr, X_val, y_tr, y_val = make_reg_data()
    calls = {"n": 0}

    class UserCallback(TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            calls["n"] += 1
            return False

    pipe = xgb_reg_pipeline(callbacks=[UserCallback()])
    pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                   scorer=get_scorer("neg_root_mean_squared_error"),
                   max_steps=10, on_step=lambda *a: None)
    assert calls["n"] == 10


# --- 3.3 classifier step views -----------------------------------------------------


def _full_fit_reference(pipe, step, X_tr, y_tr):
    full = Pipeline(clone(pipe).steps)
    full.named_steps["model"].set_params(n_estimators=step)
    full.fit(X_tr, y_tr)
    return full


@pytest.mark.parametrize("classifier", [False, True])
def test_xgboost_step_views_preserve_missing_value(monkeypatch, classifier):
    if classifier:
        X_tr, X_val, y_tr, y_val = make_clf_data(labels=(0, 1))
        y_tr, y_val = y_tr.astype(int), y_val.astype(int)
        pipe = xgb_clf_pipeline(n_estimators=3, missing=-999)
        scorer = get_scorer("accuracy")
    else:
        X_tr, X_val, y_tr, y_val = make_reg_data()
        pipe = xgb_reg_pipeline(n_estimators=3, missing=-999)
        scorer = get_scorer("neg_root_mean_squared_error")

    seen = []
    original = xgb.Booster.inplace_predict

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("missing"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xgb.Booster, "inplace_predict", spy)
    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=scorer, max_steps=1,
                   on_step=lambda *a: None)
    assert seen == [-999]


def test_xgboost_binary_probabilities_at_a_round():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=(0, 1))
    pipe = xgb_clf_pipeline()
    captured = {}

    def spy(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["pred"] = est.predict(X)
        captured["classes"] = list(est.classes_)
        return 0.0

    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=spy, max_steps=10,
                   on_step=lambda *a: None)
    proba = captured["proba"]
    assert proba.shape == (len(X_val), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert captured["classes"] == [0, 1]
    full = _full_fit_reference(pipe, 10, X_tr, y_tr)
    np.testing.assert_allclose(proba, full.predict_proba(X_val))
    np.testing.assert_array_equal(captured["pred"], full.predict(X_val))


def test_xgboost_multiclass_probabilities_follow_classes_order():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=("low", "mid", "high"))
    pipe = xgb_clf_pipeline()
    captured = {}

    def spy(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["classes"] = list(est.classes_)
        return 0.0

    pipe_numeric = xgb_clf_pipeline()
    y_tr_num = y_tr.map({"low": 0, "mid": 1, "high": 2})
    y_val_num = y_val.map({"low": 0, "mid": 1, "high": 2})
    pipe_numeric.fit_steps(X_tr, y_tr_num, X_val, y_val_num, scorer=spy,
                           max_steps=10, on_step=lambda *a: None)
    proba = captured["proba"]
    assert proba.shape == (len(X_val), 3)
    assert captured["classes"] == [0, 1, 2]
    full = _full_fit_reference(pipe_numeric, 10, X_tr, y_tr_num)
    np.testing.assert_allclose(proba, full.predict_proba(X_val))


def test_xgboost_multi_softmax_probabilities_match_a_full_fit():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=(0, 1, 2))
    pipe = xgb_clf_pipeline(objective="multi:softmax", num_class=3)
    captured = {}

    def spy(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["pred"] = est.predict(X)
        return 0.0

    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=spy, max_steps=10,
                   on_step=lambda *a: None)
    full = _full_fit_reference(pipe, 10, X_tr, y_tr)
    np.testing.assert_allclose(captured["proba"], full.predict_proba(X_val))
    np.testing.assert_array_equal(captured["pred"], full.predict(X_val))


def test_xgboost_string_labels_fail_with_xgboosts_own_error():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=("no", "yes"))
    pipe = xgb_clf_pipeline(n_estimators=5)
    with pytest.raises(ValueError, match="Invalid classes inferred"):
        pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                       scorer=get_scorer("accuracy"), max_steps=3,
                       on_step=lambda *a: None)
    # exactly as a plain fit of that classifier does
    with pytest.raises(ValueError, match="Invalid classes inferred"):
        XGBClassifier(n_estimators=5, n_jobs=1, verbosity=0).fit(X_tr, y_tr)


# --- 3.2/2.7 conformance ------------------------------------------------------------


def test_check_stepwise_passes_for_xgboost_regressor():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    check_stepwise(xgb_reg_pipeline(), X, y)


def test_check_stepwise_passes_for_xgboost_classifier():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=(0, 1))
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val]).astype(int)
    check_stepwise(xgb_clf_pipeline(), X, y)


def test_check_stepwise_passes_for_xgboost_with_early_stopping():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    check_stepwise(xgb_reg_pipeline(n_estimators=200, early_stopping_rounds=20),
                   X, y)


def test_xgboost_patience_treats_early_stopping_rounds_zero_as_disabled():
    """XGBoost disables early stopping at 0 ("if early_stopping_rounds:");
    the adapter must not report 0 as patience, which would stop the trial
    after its first step."""
    from hpo_template.stepwise import resolve_step_adapter

    adapter = resolve_step_adapter(XGBRegressor(early_stopping_rounds=0))
    assert adapter is not None
    assert adapter.patience(XGBRegressor(early_stopping_rounds=0)) is None
    assert adapter.patience(XGBRegressor(early_stopping_rounds=20)) == 20
    assert adapter.patience(XGBRegressor()) is None


# --- 4.4 an unset n_jobs follows the reservation through a real session -------------


class _ThreadRecordingXGB(XGBRegressor):
    """A real XGBoost fit that records the nthread its booster got."""

    def __init__(self, log_path=None, n_jobs=None, **kwargs):
        kwargs.setdefault("n_estimators", 10)
        kwargs.setdefault("verbosity", 0)
        super().__init__(n_jobs=n_jobs, **kwargs)
        self.log_path = log_path
        self.n_jobs = n_jobs

    def fit(self, X, y=None, **kwargs):
        import os

        super().fit(X, y, **kwargs)
        config = json.loads(self.get_booster().save_config())
        nthread = config["learner"]["generic_param"]["nthread"]
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), "nthread": nthread})
                    + "\n")
        return self


@pytest.mark.slow
def test_unset_xgboost_threads_follow_the_reservation(tmp_path):
    """XGBoost turns n_jobs=None into an explicit all-cores thread count;
    trials must still stay within their reservation (spec trial-resources)."""
    from hpo_template.search import CVSearch
    from optuna.distributions import CategoricalDistribution
    from tests.conftest import make_tiny_frame

    log_path = tmp_path / "xgb_threads.jsonl"
    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X, y = df[["x1", "x2"]], df["y"]
    search = CVSearch(
        estimator=_ThreadRecordingXGB(),
        param_distributions={
            "log_path": CategoricalDistribution([str(log_path)]),
        },
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_trials=1,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="xgb_threads",
        resources_per_trial={"cpu": 2},
    ).fit(X, y)
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    trial_entries = [e for e in entries if e["pid"] != os.getpid()]
    driver_entries = [e for e in entries if e["pid"] == os.getpid()]
    assert len(trial_entries) == 3  # one fit per fold
    # save_config serializes nthread as a string
    assert all(int(e["nthread"]) == 2 for e in trial_entries)
    # the best-estimator refit on the driver keeps XGBoost's own default
    # (nthread 0 means "unset" — all cores)
    assert len(driver_entries) == 1
    assert int(driver_entries[0]["nthread"]) == 0
    # the resolved value lived only on the trial clone
    assert search.best_estimator_.n_jobs is None
    assert "n_jobs" not in search.best_params_
