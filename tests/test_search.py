"""Tests for search.py (tasks 4.1-4.3, specs/search-estimator + hpo-modes)."""

import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from sklearn.base import BaseEstimator, RegressorMixin, clone, is_classifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GroupShuffleSplit,
    KFold,
    PredefinedSplit,
    ShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template import tracking
from hpo_template.seeds import SeedDroppedWarning
from hpo_template.search import CVSearch, HoldoutSearch, _derive_seeds
from hpo_template.stepwise import StepwisePipeline
from tests.conftest import make_tiny_frame

DISTS = {
    "model__learning_rate": FloatDistribution(low=0.01, high=0.3, log=True),
    "model__num_leaves": IntDistribution(low=2, high=64),
    "model__reg_alpha": FloatDistribution(low=1e-8, high=10.0, log=True),
}
DEFAULTS = {
    "model__learning_rate": 0.05,
    "model__num_leaves": 16,
    "model__reg_alpha": 1e-3,
}


def make_data(n_months: int = 4, rows: int = 25):
    df = make_tiny_frame(n_months=n_months, rows_per_month=rows)
    return df[["x1", "x2"]], df["y"]


def make_estimator(**model_kw):
    kw = dict(n_estimators=15, n_jobs=1, min_child_samples=1, verbosity=-1)
    kw.update(model_kw)
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(**kw)),
    ])


def make_search(tmp_path, **kw):
    """A CVSearch on the tiny frame; the shared default test search."""
    params = dict(
        estimator=make_estimator(),
        param_distributions=dict(DISTS),
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_trials=1,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="test_search",
        max_concurrent_trials=2,
    )
    params.update(kw)
    return CVSearch(**params)


def make_holdout_search(tmp_path, **kw):
    """A pruning HoldoutSearch on the tiny frame (one trailing split)."""
    params = dict(
        estimator=make_estimator(),
        param_distributions=dict(DISTS),
        validation=0.25,
        scoring="neg_root_mean_squared_error",
        n_trials=1,
        max_iter=15,
        grace_period=5,
        reduction_factor=2,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="test_search",
        max_concurrent_trials=2,
    )
    params.update(kw)
    return HoldoutSearch(**params)


def parent_runs(search):
    client = tracking.make_client(search.tracking_uri)
    exp = client.get_experiment_by_name(search.experiment_name)
    runs = client.search_runs([exp.experiment_id])
    return [r for r in runs
            if r.data.tags.get(tracking.PARENT_ROLE_TAG) == tracking.PARENT_ROLE_VALUE]


# --- 4.1 construction and validation --------------------------------------------

def test_clone_round_trip(tmp_path):
    search = make_search(tmp_path, parents=("abc", "def"), mode="warm",
                         n_seeds=2, n_startup_trials=1)
    cloned = clone(search)
    original_params = search.get_params(deep=False)
    cloned_params = cloned.get_params(deep=False)
    assert original_params.keys() == cloned_params.keys()
    for key in original_params:
        if key == "estimator":
            continue  # estimators compare by identity; the clone is equal
        a, b = cloned_params[key], original_params[key]
        if key == "error_score" and a != a and b != b:
            continue  # NaN == NaN for this comparison
        assert a == b, key
    assert repr(cloned.estimator) == repr(search.estimator)
    assert not hasattr(cloned, "parent_run_id_")


def test_clone_keeps_unfitted_estimator_independent(tmp_path):
    search = make_search(tmp_path)
    cloned = clone(search)
    assert cloned.estimator is not search.estimator
    assert cloned.param_distributions == search.param_distributions


def test_search_forwards_wrapped_estimator_classifier_tags(tmp_path):
    classifier = make_search(
        tmp_path,
        estimator=Pipeline([("model", LGBMClassifier())]),
        param_distributions={},
    )
    assert is_classifier(classifier)
    assert not is_classifier(make_search(tmp_path))


def test_invalid_mode_rejected_with_nothing_recorded(tmp_path):
    search = make_search(tmp_path, mode="hot")
    with pytest.raises(ValueError, match="fresh, warm, greedy"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_warm_budget_error_text(tmp_path):
    search = make_search(tmp_path, mode="warm", parents=("p1",),
                         n_seeds=5, n_startup_trials=10, n_trials=12)
    with pytest.raises(ValueError, match="at least 15"):
        search.fit(*make_data())


def test_warm_without_parents_rejected(tmp_path):
    search = make_search(tmp_path, mode="warm", parents=())
    with pytest.raises(ValueError, match="parent runs are required"):
        search.fit(*make_data())


def test_pruning_on_random_forest_rejected_naming_it(tmp_path):
    search = make_holdout_search(
        tmp_path,
        estimator=Pipeline([("model", RandomForestRegressor(n_estimators=5))]),
        param_distributions={"model__max_depth": IntDistribution(2, 8)},
    )
    with pytest.raises(ValueError, match="RandomForestRegressor") as exc:
        search.fit(*make_data())
    assert "enable_pruning=False" in str(exc.value)
    assert "CVSearch" in str(exc.value)


def test_pruning_with_multi_fold_validation_rejected_with_hint(tmp_path):
    """The stepwise-training delta's 5-fold scenario: a holdout search
    cannot express pruning with multi-fold validation."""
    search = make_holdout_search(tmp_path, validation=KFold(n_splits=5))
    with pytest.raises(ValueError, match="exactly one validation split") as exc:
        search.fit(*make_data())
    assert "CVSearch" in str(exc.value)
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_search_object_in_parents_rejected_with_hint(tmp_path):
    unfitted = make_search(tmp_path)
    search = make_search(tmp_path, mode="warm", parents=[unfitted])
    with pytest.raises(ValueError, match="parent_run_id_"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_reduction_factor_and_grace_period_bounds(tmp_path):
    with pytest.raises(ValueError, match="reduction_factor"):
        make_holdout_search(tmp_path, reduction_factor=1).fit(*make_data())
    with pytest.raises(ValueError, match="grace_period"):
        make_holdout_search(tmp_path, grace_period=0).fit(*make_data())
    with pytest.raises(ValueError, match="grace_period"):
        make_holdout_search(tmp_path, grace_period=99, max_iter=15).fit(
            *make_data())


def test_invalid_schedule_with_pruning_disabled(tmp_path):
    """The ASHA settings are validated whether or not pruning is enabled,
    and nothing is recorded."""
    search = make_holdout_search(tmp_path, enable_pruning=False,
                                 reduction_factor=1)
    with pytest.raises(ValueError, match="reduction_factor"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_default_outside_bounds_rejected_fresh(tmp_path):
    search = make_search(tmp_path, param_defaults={"model__learning_rate": 0.9})
    with pytest.raises(ValueError, match="model__learning_rate"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


# --- 4.2 fit: fresh/warm/greedy sessions ------------------------------------------

@pytest.mark.slow
def test_fresh_warm_greedy_sequence(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, mode="fresh", n_trials=4).fit(X, y)
    assert s1.mode_run_ == "fresh"
    assert s1.fallback_reason_ is None
    assert s1.n_trials_ == 4
    assert s1.parent_run_id_
    run = s1._client.get_run(s1.parent_run_id_)
    assert run.info.status == "FINISHED"
    assert run.data.params["mode"] == "fresh"
    assert run.data.params["direction"] == "maximize"
    assert run.data.params["data_version"] == s1.data_version_

    s2 = make_search(tmp_path, mode="warm", parents=[s1.parent_run_id_],
                     n_seeds=2, n_startup_trials=1, n_trials=4,
                     # trial-start order is proposal order at concurrency 1
                     max_concurrent_trials=1).fit(X, y)
    assert s2.mode_run_ == "warm"
    sources = s2.cv_results_["seed_source"]
    assert all(sources[:2]) and not any(sources[2:])
    assert all(p["parent_session_id"] == s1.parent_run_id_
               for p in sources[:2])
    assert sources[0]["effective_score"] >= sources[1]["effective_score"]
    parent_configs = {r.trial_id: r.config for r in s1._rows}
    seed_configs = [parent_configs[p["source_trial"]] for p in sources[:2]]
    assert s2.cv_results_["params"][:2] == seed_configs
    assert all(c not in seed_configs for c in s2.cv_results_["params"][2:])
    assert all(o == "completed" for o in s2.cv_results_["outcome"])

    s3 = make_search(tmp_path, mode="greedy", parents=[s2.parent_run_id_],
                     n_seeds=2).fit(X, y)
    assert s3.mode_run_ == "greedy"
    assert s3.n_trials_ == 2
    assert all(o == "completed" for o in s3.cv_results_["outcome"])

    # All three parents are usable seed sources.
    for s in (s1, s2, s3):
        loaded = tracking.load_parent_session(s._client, s.parent_run_id_)
        assert len(loaded.rows) == s.n_trials_


@pytest.mark.slow
def test_warm_fallback_removed_hyperparameter(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path).fit(X, y)
    narrow = {k: v for k, v in DISTS.items() if k != "model__reg_alpha"}
    s2 = make_search(tmp_path, mode="warm", parents=[s1.parent_run_id_],
                     param_distributions=narrow,
                     n_seeds=1, n_trials=2).fit(X, y)
    assert s2.mode_run_ == "fresh"
    assert "model__reg_alpha" in s2.fallback_reason_
    run = s2._client.get_run(s2.parent_run_id_)
    assert run.data.params["requested_mode"] == "warm"
    assert run.data.params["mode"] == "fresh"
    assert "model__reg_alpha" in run.data.tags["fallback_reason"]


@pytest.mark.slow
def test_warm_fallback_estimator_change(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path).fit(X, y)
    rf = Pipeline([("model", RandomForestRegressor(n_estimators=5,
                                                   random_state=0))])
    s2 = make_search(
        tmp_path, mode="warm", parents=[s1.parent_run_id_],
        estimator=rf,
        param_distributions={"model__max_depth": IntDistribution(2, 8)},
        n_seeds=1, n_trials=2,
    ).fit(X, y)
    assert s2.mode_run_ == "fresh"
    assert "estimator changed" in s2.fallback_reason_


@pytest.mark.slow
def test_warm_fallback_no_usable_seeds_warns_and_records_drops(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, n_trials=4).fit(X, y)
    # A learning_rate range that excludes every completed parent config.
    lrs = sorted({r.config["model__learning_rate"] for r in s1._rows
                  if r.outcome == "completed"})
    assert lrs
    lo, hi = lrs[-1] * 1.2, lrs[-1] * 1.5
    narrow = dict(DISTS)
    narrow["model__learning_rate"] = FloatDistribution(low=lo, high=hi, log=True)
    with pytest.warns(SeedDroppedWarning, match="model__learning_rate"):
        s2 = make_search(tmp_path, mode="warm", parents=[s1.parent_run_id_],
                         param_distributions=narrow,
                         n_seeds=2, n_trials=2).fit(X, y)
    assert s2.mode_run_ == "fresh"
    assert s2.fallback_reason_ == "no usable seeds"
    run = s2._client.get_run(s2.parent_run_id_)
    drops = json.loads(run.data.params["seed_drops"])
    assert all(d["hyperparameter"] == "model__learning_rate" for d in drops)
    assert all(d["parent_session_id"] == s1.parent_run_id_ for d in drops)


@pytest.mark.slow
def test_greedy_retrains_out_of_space_configs_verbatim(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, n_trials=4).fit(X, y)
    parent_configs = {json.dumps(r.config, sort_keys=True) for r in s1._rows
                      if r.outcome == "completed"}
    # Current space narrows learning_rate and drops reg_alpha; greedy
    # ignores both and retrains the parents' configs as recorded.
    narrow = {
        "model__learning_rate": FloatDistribution(low=0.02, high=0.05, log=True),
        "model__num_leaves": DISTS["model__num_leaves"],
    }
    s2 = make_search(tmp_path, mode="greedy", parents=[s1.parent_run_id_],
                     param_distributions=narrow, n_seeds=2).fit(X, y)
    assert s2.mode_run_ == "greedy"
    for config in s2.cv_results_["params"]:
        assert json.dumps(config, sort_keys=True) in parent_configs
        assert "model__reg_alpha" in config  # retrained verbatim


@pytest.mark.slow
def test_greedy_fails_on_parameter_the_estimator_lacks(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path).fit(X, y)
    from sklearn.ensemble import GradientBoostingRegressor

    gbr = Pipeline([("model", GradientBoostingRegressor(n_estimators=5))])
    s2 = make_search(tmp_path, mode="greedy", parents=[s1.parent_run_id_],
                     estimator=gbr,
                     param_distributions={"model__learning_rate":
                                          FloatDistribution(0.01, 0.3)},
                     n_seeds=1)
    with pytest.raises(ValueError, match="model__num_leaves|model__learning_rate"):
        s2.fit(X, y)
    failed = [r for r in parent_runs(s2) if r.info.status == "FAILED"]
    assert len(failed) == 1


@pytest.mark.slow
def test_greedy_accepts_unknown_distribution_names_and_defaults(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path).fit(X, y)
    weird = dict(DISTS)
    weird["totally_unknown"] = FloatDistribution(0.0, 1.0)
    s2 = make_search(
        tmp_path, mode="greedy", parents=[s1.parent_run_id_],
        param_distributions=weird,
        param_defaults={"model__learning_rate": 99.0, "totally_unknown": 0.5},
        n_seeds=1,
    ).fit(X, y)
    assert s2.mode_run_ == "greedy"
    assert s2.n_trials_ == 1


def test_int_random_state_seeds_sampler_directly_and_is_reproducible():
    assert _derive_seeds(7)[0] == 7
    assert _derive_seeds(7) == _derive_seeds(7)
    # NumPy integers are integers too (previously fell back to seed 0).
    assert _derive_seeds(np.int64(7)) == _derive_seeds(7)


def test_randomstate_instance_is_accepted_and_advanced():
    a = _derive_seeds(np.random.RandomState(7))
    assert a == _derive_seeds(np.random.RandomState(7))
    rng = np.random.RandomState(7)
    assert _derive_seeds(rng) != _derive_seeds(rng)


def test_none_random_state_draws_from_global_numpy_state():
    state = np.random.get_state()
    try:
        np.random.seed(123)
        first = _derive_seeds(None)
        np.random.seed(123)
        assert _derive_seeds(None) == first
        # Unseeded sessions no longer share one sampler seed.
        assert len({_derive_seeds(None)[0] for _ in range(5)}) > 1
    finally:
        np.random.set_state(state)


def test_invalid_random_state_rejected():
    with pytest.raises(ValueError):
        _derive_seeds("seven")


@pytest.mark.usefixtures("in_process_tuning")
def test_fit_accepts_randomstate_instance(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, random_state=np.random.RandomState(7)).fit(X, y)
    run = s._client.get_run(s.parent_run_id_)
    assert int(run.data.params["refit_random_state"]) == _derive_seeds(
        np.random.RandomState(7))[1]


@pytest.mark.usefixtures("in_process_tuning")
def test_refit_config_uses_common_seed_for_none_random_state(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, estimator=make_estimator(random_state=None),
                    random_state=7).fit(X, y)
    run = s._client.get_run(s.parent_run_id_)
    seed = int(run.data.params["refit_random_state"])
    assert s._refit_config["model__random_state"] == seed
    assert s.best_estimator_.named_steps["model"].random_state == seed


@pytest.mark.slow
def test_cv_results_as_dataframe(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, n_trials=4).fit(X, y)
    df = pd.DataFrame(s.cv_results_)
    assert len(df) == s.n_trials_
    for col in ("params", "mean_test_score", "std_test_score",
                "rank_test_score", "split0_test_score", "split1_test_score",
                "split2_test_score", "outcome", "seed_source"):
        assert col in df.columns
    best = df.loc[s.best_index_]
    assert best["rank_test_score"] == 1
    assert s.best_score_ == pytest.approx(best["mean_test_score"])


@pytest.mark.slow
def test_return_train_score_adds_train_columns(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, return_train_score=True).fit(X, y)
    assert "mean_train_score" in s.cv_results_
    assert "split0_train_score" in s.cv_results_


class _FailingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, fail: bool = True):
        self.fail = fail

    def fit(self, X, y):
        raise RuntimeError("boom")

    def predict(self, X):
        return np.zeros(len(X))


@pytest.mark.slow
def test_all_trials_failing_fails_fit_and_marks_parent(tmp_path):
    X, y = make_data()
    search = make_search(
        tmp_path,
        estimator=Pipeline([("model", _FailingRegressor())]),
        param_distributions={"model__fail": CategoricalDistribution([True])},
        n_trials=2,
    )
    with pytest.raises(ValueError, match="no trial completed"):
        search.fit(X, y)
    failed = [r for r in parent_runs(search) if r.info.status == "FAILED"]
    assert len(failed) == 1
    assert not hasattr(search, "best_params_")


@pytest.mark.slow
def test_stepwise_session_refit_uses_best_step(tmp_path):
    X, y = make_data()
    n = len(X)
    split = np.full(n, -1)
    split[int(n * 0.75):] = 0
    s = make_holdout_search(tmp_path, n_trials=4, max_iter=15, grace_period=5,
                            validation=PredefinedSplit(split)).fit(X, y)
    assert s._best_training_length is not None
    assert s.best_estimator_.named_steps["model"].booster_.num_trees() == \
        s._best_training_length


# --- 4.3 delegation, score, summary ------------------------------------------------

@pytest.mark.usefixtures("in_process_tuning")
def test_predict_delegates_to_best_estimator(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path).fit(X, y)
    np.testing.assert_allclose(
        s.predict(X), s.best_estimator_.predict(X)
    )


@pytest.mark.usefixtures("in_process_tuning")
def test_refit_false_disables_prediction_and_score(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, refit=False).fit(X, y)
    assert not hasattr(s, "best_estimator_")
    assert s.best_params_  # results are still available
    with pytest.raises(ValueError, match="refit"):
        s.predict(X)
    with pytest.raises(ValueError, match="refit"):
        s.score(X, y)
    with pytest.raises(ValueError, match="refit"):
        s.promote(X, y)


@pytest.mark.usefixtures("in_process_tuning")
def test_score_returns_scorer_value_and_logs(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path).fit(X, y)
    X_test, y_test = make_data(n_months=2)
    value = s.score(X_test, y_test)
    expected = s.scorer_(s.best_estimator_, X_test, y_test)
    assert value == pytest.approx(expected)
    run = s._client.get_run(s.parent_run_id_)
    history = s._client.get_metric_history(s.parent_run_id_, "test_score")
    assert history[-1].value == pytest.approx(value)
    test_inputs = [di for di in run.inputs.dataset_inputs
                   if {t.key: t.value for t in di.tags}.get("context") == "test"]
    assert len(test_inputs) == 1


@pytest.mark.usefixtures("in_process_tuning")
def test_failed_score_marks_tag_and_keeps_parent_usable(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path).fit(X, y)
    with pytest.raises(Exception):
        s.score(X.iloc[:5, :1], y.iloc[:5])  # wrong feature count
    run = s._client.get_run(s.parent_run_id_)
    assert run.info.status == "FINISHED"
    assert tracking.SCORE_ERROR_TAG in run.data.tags
    # still usable as a seed source
    loaded = tracking.load_parent_session(s._client, s.parent_run_id_)
    assert loaded.rows
    s2 = make_search(tmp_path, mode="warm", parents=[s.parent_run_id_],
                     n_seeds=1, n_trials=2).fit(X, y)
    assert s2.mode_run_ == "warm"


@pytest.mark.usefixtures("in_process_tuning")
def test_summary_prints_session_report(tmp_path, capsys):
    X, y = make_data()
    s = make_search(tmp_path, data_label="snap-1").fit(X, y)
    s.score(X, y)
    s.summary()
    out = capsys.readouterr().out
    assert "requested=fresh run=fresh" in out
    assert s.data_version_ in out
    assert "snap-1" in out
    assert "completed" in out
    assert "best score" in out
    assert "test score" in out


# --- classification -----------------------------------------------------------------

def make_clf_data(labels=("no", "yes"), n_months: int = 4, rows: int = 40):
    df = make_tiny_frame(n_months=n_months, rows_per_month=rows)
    idx = df["x1"] + 0.5 * df["x2"]
    cuts = np.quantile(idx, np.linspace(0, 1, len(labels) + 1)[1:-1])
    y = pd.Series(np.array(labels, dtype=object)[np.digitize(idx, cuts)],
                  name="y")
    return df[["x1", "x2"]], y


@pytest.mark.slow
def test_classifier_with_string_labels_end_to_end(tmp_path):
    X, y = make_clf_data()
    clf = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMClassifier(n_estimators=15, n_jobs=1,
                                 min_child_samples=1, verbosity=-1)),
    ])
    s = make_search(tmp_path, estimator=clf, scoring="neg_log_loss").fit(X, y)
    assert list(s.classes_) == ["no", "yes"]
    proba = s.predict_proba(X)
    assert proba.shape == (len(X), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    # columns follow classes_ order: compare with the best estimator directly
    np.testing.assert_allclose(proba, s.best_estimator_.predict_proba(X))
    assert set(s.predict(X)) <= {"no", "yes"}
    assert hasattr(s, "decision_function") == hasattr(
        s.best_estimator_, "decision_function"
    )
    roc_auc = get_scorer("roc_auc")
    assert roc_auc(s, X, y) == pytest.approx(roc_auc(s.best_estimator_, X, y))


@pytest.mark.slow
def test_scorer_falls_back_when_decision_function_is_unavailable(tmp_path):
    X, y = make_clf_data()
    estimator = Pipeline([
        ("model", RandomForestClassifier(n_estimators=2, random_state=0)),
    ])
    search = make_search(
        tmp_path,
        estimator=estimator,
        param_distributions={
            "model__max_depth": IntDistribution(2, 4),
        },
        scoring="roc_auc",
        n_trials=1,
    ).fit(X, y)
    assert not hasattr(search.best_estimator_, "decision_function")
    assert not hasattr(search, "decision_function")
    roc_auc = get_scorer("roc_auc")
    assert roc_auc(search, X, y) == pytest.approx(
        roc_auc(search.best_estimator_, X, y)
    )


@pytest.mark.slow
def test_decision_function_delegates_when_estimator_supports_it(tmp_path):
    X, y = make_clf_data()
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    search = make_search(
        tmp_path,
        estimator=estimator,
        param_distributions={
            "model__C": FloatDistribution(0.1, 1.0),
        },
        scoring="roc_auc",
        n_trials=1,
    ).fit(X, y)
    assert hasattr(search, "decision_function")
    np.testing.assert_allclose(
        search.decision_function(X),
        search.best_estimator_.decision_function(X),
    )


# --- review regressions -------------------------------------------------------

@pytest.mark.slow
def test_all_nan_scores_fail_with_clear_error(tmp_path):
    X, y = make_data()

    def nan_scorer(estimator, X_, y_):
        return float("nan")

    search = make_search(tmp_path, scoring=nan_scorer, n_trials=2)
    with pytest.raises(ValueError, match="no trial completed"):
        search.fit(X, y)


@pytest.mark.slow
def test_error_score_raise_fails_the_session(tmp_path):
    X, y = make_data()
    search = make_search(
        tmp_path,
        estimator=Pipeline([("model", _FailingRegressor())]),
        param_distributions={"model__fail": CategoricalDistribution([True])},
        n_trials=1,
        error_score="raise",
    )
    with pytest.raises(RuntimeError, match="error_score='raise'"):
        search.fit(X, y)
    failed = [r for r in parent_runs(search) if r.info.status == "FAILED"]
    assert len(failed) == 1


@pytest.mark.usefixtures("in_process_tuning")
def test_refit_false_fit_clears_previous_best_estimator(tmp_path):
    X, y = make_data()
    search = make_search(tmp_path).fit(X, y)
    assert hasattr(search, "best_estimator_")
    search.set_params(refit=False)
    search.fit(X, y)
    assert not hasattr(search, "best_estimator_")
    with pytest.raises(ValueError, match="refit"):
        search.predict(X)


@pytest.mark.slow
def test_failed_second_fit_invalidates_previous_fitted_state(tmp_path):
    X, y = make_data()
    search = make_search(tmp_path).fit(X, y)
    search.set_params(
        estimator=Pipeline([("model", _FailingRegressor())]),
        param_distributions={
            "model__fail": CategoricalDistribution([True]),
        },
        n_trials=1,
    )
    with pytest.raises(ValueError, match="no trial completed"):
        search.fit(X, y)
    for name in ("parent_run_id_", "best_params_", "best_estimator_"):
        assert not hasattr(search, name)
    with pytest.raises(Exception):
        search.predict(X)
    with pytest.raises(Exception):
        search.promote(X, y)


@pytest.mark.usefixtures("in_process_tuning")
def test_result_preparation_failure_marks_parent_failed(
    tmp_path, monkeypatch
):
    X, y = make_data()
    search = make_search(tmp_path, n_trials=1)

    def fail_results(*args, **kwargs):
        raise RuntimeError("could not build results")

    monkeypatch.setattr(search, "_build_cv_results", fail_results)
    with pytest.raises(RuntimeError, match="could not build results"):
        search.fit(X, y)
    runs = parent_runs(search)
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert not hasattr(search, "parent_run_id_")


def test_invalid_trial_resources_rejected_before_recording(tmp_path):
    with pytest.raises(ValueError, match="max_concurrent_trials"):
        make_search(tmp_path, max_concurrent_trials=0).fit(*make_data())
    with pytest.raises(ValueError, match="resources_per_trial"):
        make_search(tmp_path, resources_per_trial={"cpu": -1}).fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


@pytest.mark.parametrize("resources, match", [
    ({"cpus": 2}, "unknown resource 'cpus'"),
    ({"gpu": -1}, r"\['gpu'\].*got -1"),
    ({"gpu": 1.5}, r"\['gpu'\].*got 1.5"),
    ({"gpu": 0.00001}, r"\['gpu'\].*got 1e-05"),
    ({"gpu": 0.12345}, r"\['gpu'\].*got 0.12345"),
    ({"gpu": True}, r"\['gpu'\].*got True"),
    ({"gpu": "1"}, r"\['gpu'\].*got '1'"),
    ({"gpu": float("nan")}, r"\['gpu'\].*got nan"),
    ({"gpu": float("inf")}, r"\['gpu'\].*got inf"),
    ({"cpu": 0}, "at least 1"),
    ({"cpu": 1.5}, "whole number"),
    ({"cpu": True}, "whole number"),
    ({"memory": -1}, "non-negative"),
    ({"memory": "4 gigs"}, "invalid memory size"),
    ({"memory": 1.5}, "byte count or a size string"),
    ("4GB", "must be a dict"),
])
def test_resources_per_trial_rejections_record_nothing(tmp_path, resources,
                                                       match):
    search = make_search(tmp_path, resources_per_trial=resources)
    with pytest.raises(ValueError, match=match):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


@pytest.mark.slow
def test_resources_per_trial_parameter_is_not_mutated(tmp_path):
    resources = {"cpu": 1, "memory": "1GiB"}
    search = make_search(tmp_path, resources_per_trial=resources, n_trials=1)
    search.fit(*make_data())
    assert search.get_params()["resources_per_trial"] == \
        {"cpu": 1, "memory": "1GiB"}
    assert search._resolved_resources == {
        "cpu": 1, "memory": 2**30, "gpu": 0}


def test_ray_address_parameter_kept_and_cloned(tmp_path):
    search = make_search(tmp_path, ray_address="auto")
    assert search.get_params()["ray_address"] == "auto"
    assert clone(search).ray_address == "auto"
    assert make_search(tmp_path).ray_address is None


@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_ray_address_rejected_before_recording(tmp_path, empty):
    search = make_search(tmp_path, ray_address=empty)
    with pytest.raises(ValueError, match="empty string"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_ray_client_address_rejected_before_recording(tmp_path):
    search = make_search(tmp_path, ray_address="ray://head:10001")
    with pytest.raises(ValueError, match="ray job submit"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_existing_ray_client_connection_rejected_before_recording(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("ray.util.client.ray.is_connected", lambda: True)
    search = make_search(tmp_path)
    with pytest.raises(ValueError, match="ray job submit"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


@pytest.mark.slow
def test_infeasible_resources_rejected_before_recording(tmp_path):
    search = make_search(tmp_path, resources_per_trial={"cpu": 10_000})
    with pytest.raises(ValueError, match="10000 CPU"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


class _ThreadProbeRegressor(BaseEstimator, RegressorMixin):
    """Records the native thread limit seen inside every fit (design D6)."""

    def __init__(self, log_path=None):
        self.log_path = log_path

    def fit(self, X, y):
        import os

        import threadpoolctl

        pools = threadpoolctl.threadpool_info()
        with open(self.log_path, "a") as f:
            f.write(json.dumps({
                "pid": os.getpid(),
                "threads": max(p["num_threads"] for p in pools),
            }) + "\n")
        self._mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._mean)


@pytest.mark.slow
def test_trials_limited_to_reserved_native_threads(tmp_path):
    """Trials see their CPU reservation as the native thread limit; the
    best-estimator refit and the promotion refits run unlimited on the
    driver (spec: training threads match reserved CPUs)."""
    import os

    import threadpoolctl

    log_path = tmp_path / "threads.jsonl"

    def driver_limit():
        return max(p["num_threads"] for p in threadpoolctl.threadpool_info())

    X, y = make_data()
    expected_driver = driver_limit()
    common = dict(
        estimator=_ThreadProbeRegressor(),
        param_distributions={"log_path": CategoricalDistribution([str(log_path)])},
        scoring="neg_root_mean_squared_error",
        n_trials=2,
        resources_per_trial={"cpu": 2},
        model_name="thread_probe_champion",
    )
    first = make_search(tmp_path, **common).fit(X, y)
    first.promote(X, y)
    second = make_search(tmp_path, **common).fit(X, y)
    second.promote(X, y)  # a champion exists: it is refit on the driver

    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    trial_entries = [e for e in entries if e["pid"] != os.getpid()]
    driver_entries = [e for e in entries if e["pid"] == os.getpid()]
    # 2 searches x 2 trials x 3 folds, each fit inside its trial's limit
    assert len(trial_entries) == 12
    assert all(e["threads"] == 2 for e in trial_entries)
    # 2 best-estimator refits + 1 champion promotion refit
    assert len(driver_entries) == 3
    assert all(e["threads"] == expected_driver for e in driver_entries)
    # the search never injected a thread setting into the estimator
    assert set(second.best_estimator_.get_params()) == {"log_path"}


class _ThreadRecordingLGBM(LGBMRegressor):
    """A real LightGBM fit that records the num_threads its booster got."""

    def __init__(self, log_path=None, n_jobs=None, **kwargs):
        kwargs.setdefault("n_estimators", 10)
        kwargs.setdefault("min_child_samples", 1)
        kwargs.setdefault("verbosity", -1)
        super().__init__(n_jobs=n_jobs, **kwargs)
        self.log_path = log_path
        self.n_jobs = n_jobs

    def fit(self, X, y=None, **kwargs):
        import os

        super().fit(X, y, **kwargs)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({
                "pid": os.getpid(),
                "num_threads": self.booster_.params.get("num_threads"),
            }) + "\n")
        return self


@pytest.mark.slow
def test_unset_lightgbm_threads_follow_the_reservation(tmp_path):
    """LightGBM resolves an unset n_jobs to every physical core, overriding
    OpenMP defaults; trials must still stay within their reservation."""
    import os

    from lightgbm.sklearn import _LGBMCpuCount

    log_path = tmp_path / "lgbm_threads.jsonl"
    X, y = make_data()
    search = make_search(
        tmp_path,
        estimator=_ThreadRecordingLGBM(),
        param_distributions={
            "log_path": CategoricalDistribution([str(log_path)]),
        },
        n_trials=1,
        resources_per_trial={"cpu": 2},
    ).fit(X, y)
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    trial_entries = [e for e in entries if e["pid"] != os.getpid()]
    driver_entries = [e for e in entries if e["pid"] == os.getpid()]
    assert len(trial_entries) == 3  # one fit per fold
    assert all(e["num_threads"] == 2 for e in trial_entries)
    # the best-estimator refit on the driver keeps LightGBM's own default
    assert len(driver_entries) == 1
    assert driver_entries[0]["num_threads"] == \
        _LGBMCpuCount(only_physical_cores=True)
    # the resolved value lived only on the trial clone
    assert search.best_estimator_.n_jobs is None
    assert "n_jobs" not in search.best_params_


# --- storage locations (artifact-storage spec) ---------------------------------

def test_storage_parameters_clone_and_get_params(tmp_path):
    search = make_search(tmp_path, artifact_location="/shared/hpo",
                         storage_path="file:///shared/ray")
    params = search.get_params(deep=False)
    assert params["artifact_location"] == "/shared/hpo"
    assert params["storage_path"] == "file:///shared/ray"
    cloned = clone(search)
    assert cloned.artifact_location == "/shared/hpo"
    assert cloned.storage_path == "file:///shared/ray"
    # Construction stores the value verbatim; validation happens in fit.
    make_search(tmp_path, artifact_location="ftp2://x")


def test_rejected_storage_leaves_nothing_recorded(tmp_path):
    search = make_search(tmp_path, artifact_location="gs://bucket/hpo")
    with pytest.raises(ValueError, match="gs"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


@pytest.mark.slow
def test_configured_storage_locations_are_used_and_recorded(tmp_path):
    X, y = make_data()
    location = tmp_path / "artifacts"
    results = tmp_path / "ray-results"
    s = make_search(tmp_path, artifact_location=str(location),
                    storage_path=str(results),
                    model_name="storage_champion").fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["artifact_location"] == location.as_uri()  # file://<abs dir>
    assert p["storage_path"] == str(results)
    run_artifacts = location / s.parent_run_id_ / "artifacts"
    assert (run_artifacts / "trials.jsonl").is_file()
    assert list(results.rglob("params.json"))  # per-trial result dirs
    s.promote(X, y)
    assert (run_artifacts / "model").is_dir()

    # a warm session reads its parent's table back from that location
    s2 = make_search(tmp_path, artifact_location=str(location),
                     storage_path=str(results), mode="warm",
                     parents=[s.parent_run_id_], n_seeds=1,
                     n_trials=2).fit(X, y)
    assert s2.mode_run_ == "warm"
    seed_rows = [p for p in s2.cv_results_["seed_source"] if p]
    assert seed_rows[0]["parent_session_id"] == s.parent_run_id_


@pytest.mark.slow
def test_ray_storage_resolved_without_deprecation_warning(tmp_path, monkeypatch):
    import warnings

    ray_storage = tmp_path / "ray-storage"
    monkeypatch.setenv("RAY_STORAGE", str(ray_storage))
    X, y = make_data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = make_search(tmp_path).fit(X, y)
    assert not [w for w in caught if "RAY_STORAGE" in str(w.message)]
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["storage_path"] == str(ray_storage)
    assert list(ray_storage.rglob("params.json"))  # trials landed there


@pytest.mark.slow
def test_relative_storage_path_resolved_before_tuning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y = make_data()
    s = make_search(tmp_path, storage_path="ray-results").fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["storage_path"] == str(tmp_path / "ray-results")
    assert list((tmp_path / "ray-results").rglob("params.json"))


# --- holdout validation split (search-estimator delta) -----------------------------

def test_trailing_fraction_split():
    X, y = make_data(n_months=16)  # 400 rows
    assert len(X) == 400
    search = make_holdout_search(tmp_path=None, validation=0.25)
    folds, description = search._resolve_folds(X, y, None)
    (train_idx, val_idx), = folds
    assert list(train_idx) == list(range(300))
    assert list(val_idx) == list(range(300, 400))
    assert description == "holdout(fraction=0.25)"


def test_fraction_without_floating_point_drift():
    X, y = make_data(n_months=16)
    search = make_holdout_search(tmp_path=None, validation=0.07)
    folds, _ = search._resolve_folds(X, y, None)
    (_, val_idx), = folds
    assert len(val_idx) == 28  # not 29


def test_predefined_validation_split():
    X, y = make_data()
    n = len(X)
    fold = np.full(n, -1)
    fold[int(n * 0.75):] = 0
    search = make_holdout_search(tmp_path=None,
                                 validation=PredefinedSplit(fold))
    folds, description = search._resolve_folds(X, y, None)
    (train_idx, val_idx), = folds
    assert list(train_idx) == list(range(int(n * 0.75)))
    assert list(val_idx) == list(range(int(n * 0.75), n))
    assert "PredefinedSplit" in description


def test_single_split_shuffle_splitter():
    X, y = make_data()
    search = make_holdout_search(
        tmp_path=None, validation=ShuffleSplit(n_splits=1, random_state=0))
    folds, description = search._resolve_folds(X, y, None)
    assert len(folds) == 1
    assert "ShuffleSplit" in description


def test_one_explicit_index_pair():
    X, y = make_data()
    n = len(X)
    pair = (np.arange(0, n - 20), np.arange(n - 20, n))
    search = make_holdout_search(tmp_path=None, validation=[pair])
    folds, _ = search._resolve_folds(X, y, None)
    (train_idx, val_idx), = folds
    assert list(train_idx) == list(pair[0])
    assert list(val_idx) == list(pair[1])


def test_group_aware_holdout():
    X, y = make_data()
    groups = np.repeat(np.arange(len(X) // 5), 5)
    search = make_holdout_search(
        tmp_path=None,
        validation=GroupShuffleSplit(n_splits=1, random_state=0))
    folds, _ = search._resolve_folds(X, y, groups)
    (train_idx, val_idx), = folds
    assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))


@pytest.mark.parametrize("bad", [5, np.int64(5), True, np.bool_(True), None])
def test_integer_boolean_none_validation_rejected(tmp_path, bad):
    search = make_holdout_search(tmp_path, validation=bad)
    with pytest.raises(ValueError, match="not a valid holdout validation"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_two_index_pairs_rejected(tmp_path):
    X, y = make_data()
    n = len(X)
    pairs = [(np.arange(0, n - 40), np.arange(n - 40, n - 20)),
             (np.arange(0, n - 20), np.arange(n - 20, n))]
    search = make_holdout_search(tmp_path, validation=pairs)
    with pytest.raises(ValueError, match="exactly one validation split"):
        search.fit(X, y)
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_inconsistent_xy_lengths_rejected_on_the_fraction_path(tmp_path):
    X, y = make_data()
    search = make_holdout_search(tmp_path, validation=0.2)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        search.fit(X, y.iloc[:-3])


def test_fraction_out_of_range_rejected(tmp_path):
    search = make_holdout_search(tmp_path, validation=1.0)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        search.fit(*make_data())
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_empty_side_rejected(tmp_path):
    X, y = make_data()
    search = make_holdout_search(tmp_path, validation=0.5)
    with pytest.raises(ValueError, match="empty training side"):
        search.fit(X.iloc[:1], y.iloc[:1])
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_predefined_split_with_no_training_rows_rejected(tmp_path):
    X, y = make_data()
    search = make_holdout_search(
        tmp_path, validation=PredefinedSplit(np.zeros(len(X), dtype=int)))
    with pytest.raises(ValueError, match="empty training side"):
        search.fit(X, y)
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


def test_fraction_with_groups_rejected(tmp_path):
    X, y = make_data()
    groups = np.repeat(np.arange(len(X) // 5), 5)
    search = make_holdout_search(tmp_path, validation=0.2)
    with pytest.raises(ValueError, match="ignores groups") as exc:
        search.fit(X, y, groups)
    assert "GroupShuffleSplit" in str(exc.value)
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


# --- holdout results (search-estimator delta) ---------------------------------------

@pytest.mark.usefixtures("in_process_tuning")
def test_holdout_results_have_one_split_column_and_zero_std(tmp_path):
    X, y = make_data()
    s = make_holdout_search(tmp_path).fit(X, y)
    df = pd.DataFrame(s.cv_results_)
    assert "split0_test_score" in df.columns
    assert "split1_test_score" not in df.columns
    assert (df["std_test_score"] == 0).all()


@pytest.mark.usefixtures("in_process_tuning")
def test_pruning_holdout_fit_refits_at_the_best_step(tmp_path):
    """The in-process trial reports steps=15/best_step=7: the refit trains
    for exactly the best step (fit_with_length)."""
    X, y = make_data()
    s = make_holdout_search(tmp_path).fit(X, y)
    assert s._stepwise is True
    assert s._best_training_length == 7
    assert s.best_estimator_.named_steps["model"].booster_.num_trees() == 7
    assert s._pruning_settings.max_iter == 15


@pytest.mark.usefixtures("in_process_tuning")
def test_pruning_holdout_promotes_in_process(tmp_path):
    X, y = make_data()
    s = make_holdout_search(tmp_path, model_name="holdout_champion").fit(X, y)
    outcome = s.promote(X, y)
    assert outcome.champion_version == 1


def test_holdout_clone_round_trip(tmp_path):
    search = make_holdout_search(tmp_path, validation=0.3, enable_pruning=False,
                                 max_iter=50, grace_period=7,
                                 reduction_factor=4)
    cloned = clone(search)
    original_params = search.get_params(deep=False)
    cloned_params = cloned.get_params(deep=False)
    assert original_params.keys() == cloned_params.keys()
    for key in original_params:
        if key == "estimator":
            continue
        a, b = cloned_params[key], original_params[key]
        if key == "error_score" and a != a and b != b:
            continue  # NaN == NaN for this comparison
        assert a == b, key
    assert cloned.validation == 0.3
    assert cloned.max_iter == 50


@pytest.mark.usefixtures("in_process_tuning")
def test_holdout_with_pruning_disabled_runs_single_fits(tmp_path):
    X, y = make_data()
    s = make_holdout_search(tmp_path, enable_pruning=False).fit(X, y)
    assert s._stepwise is False
    assert s._best_training_length is None
    assert s._pruning_settings.enabled is False
    assert s._pruning_settings.max_iter == 15  # still recorded
    assert s.cv_results_["training_length"] == [None]
    assert hasattr(s, "best_estimator_")  # plain refit happened


@pytest.mark.usefixtures("in_process_tuning")
def test_set_params_after_fit_cannot_disable_the_stepwise_refit_path(
    tmp_path,
):
    """The pruning settings are resolved once at fit; later set_params
    calls change nothing the session recorded or promotes."""
    X, y = make_data()
    s = make_holdout_search(tmp_path, model_name="frozen_champion").fit(X, y)
    assert s._stepwise is True
    s.set_params(enable_pruning=False, max_iter=2)
    assert s._stepwise is True
    assert s._pruning_settings.max_iter == 15
    outcome = s.promote(X, y)
    assert outcome.champion_version == 1


@pytest.mark.usefixtures("in_process_tuning")
def test_holdout_splitter_class_recorded_under_the_cv_param(tmp_path):
    X, y = make_data()
    n = len(X)
    fold = np.full(n, -1)
    fold[int(n * 0.75):] = 0
    s = make_holdout_search(
        tmp_path, validation=PredefinedSplit(fold)).fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert "PredefinedSplit" in p["cv"]
    assert p["n_splits"] == "1"


# --- CVSearch (search-estimator delta) ----------------------------------------------

def test_cv_search_rejects_pruning_parameters(tmp_path):
    with pytest.raises(TypeError, match="enable_pruning"):
        make_search(tmp_path, enable_pruning=True)
    with pytest.raises(TypeError, match="max_iter"):
        make_search(tmp_path, max_iter=100)
    with pytest.raises(TypeError, match="validation"):
        make_search(tmp_path, validation=0.2)


def test_cv_search_group_aware_splitter():
    from sklearn.model_selection import GroupKFold

    X, y = make_data()
    groups = np.repeat(np.arange(len(X) // 5), 5)
    search = make_search(tmp_path=None, cv=GroupKFold(n_splits=3))
    folds, description = search._resolve_folds(X, y, groups)
    assert len(folds) == 3
    assert "GroupKFold" in description
    for train_idx, val_idx in folds:
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))


@pytest.mark.usefixtures("in_process_tuning")
def test_cv_search_never_runs_stepwise(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path).fit(X, y)
    assert s._stepwise is False
    assert s._best_training_length is None
    assert s._pruning_settings is None


@pytest.mark.usefixtures("in_process_tuning")
def test_cv_search_refit_false(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, refit=False).fit(X, y)
    assert s._stepwise is False
    assert s._best_training_length is None
    assert not hasattr(s, "best_estimator_")


@pytest.mark.usefixtures("in_process_tuning")
def test_cv_search_promote_refits_with_a_plain_fit(tmp_path, monkeypatch):
    """Cross-protocol promotion: a CVSearch promoting over a champion
    registered by a pruned HoldoutSearch refits the champion with one
    full-length plain fit (no step-wise training in the current session)."""
    X, y = make_data()
    champion = make_holdout_search(
        tmp_path, model_name="cv_champion").fit(X, y)
    champion.promote(X, y)

    calls = []
    original = StepwisePipeline.fit_with_length

    def spy(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StepwisePipeline, "fit_with_length", spy)
    s = make_search(tmp_path, model_name="cv_champion").fit(X, y)
    outcome = s.promote(X, y)
    assert outcome.champion_test is not None  # the champion was refit
    assert not calls  # ... with a plain fit, never fit_with_length


def test_cv_search_iterable_with_an_empty_side_rejected(tmp_path):
    X, y = make_data()
    n = len(X)
    pairs = [(np.array([], dtype=int), np.arange(n - 20, n))]
    search = make_search(tmp_path, cv=pairs)
    with pytest.raises(ValueError, match="empty"):
        search.fit(X, y)
    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    assert client.get_experiment_by_name("test_search") is None


@pytest.mark.slow
def test_cv_search_per_fold_mean_with_five_folds(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, cv=5, n_trials=2).fit(X, y)
    df = pd.DataFrame(s.cv_results_)
    for j in range(5):
        assert f"split{j}_test_score" in df.columns
    np.testing.assert_allclose(
        df["mean_test_score"],
        df[[f"split{j}_test_score" for j in range(5)]].mean(axis=1),
    )


@pytest.mark.slow
def test_cv_search_single_predefined_split_without_pruning(tmp_path):
    X, y = make_data()
    n = len(X)
    fold = np.full(n, -1)
    fold[int(n * 0.75):] = 0
    s = make_search(tmp_path, cv=PredefinedSplit(fold), n_trials=2).fit(X, y)
    assert all(o == "completed" for o in s.cv_results_["outcome"])
    assert s._stepwise is False
    run = s._client.get_run(s.parent_run_id_)
    assert "PredefinedSplit" in run.data.params["cv"]
    assert run.data.params["n_splits"] == "1"


# --- signature parity (design Risks) -------------------------------------------------

def test_search_signatures_parity():
    import inspect

    holdout = inspect.signature(HoldoutSearch.__init__).parameters
    cv = inspect.signature(CVSearch.__init__).parameters
    protocol_only = {"validation", "enable_pruning", "max_iter",
                     "grace_period", "reduction_factor"}
    assert set(holdout) - set(cv) == protocol_only
    assert set(cv) - set(holdout) == {"cv"}
    for name in set(holdout) & set(cv):
        if name == "self":
            continue
        # identity, so np.nan compares correctly
        assert holdout[name].default is cv[name].default, name


@pytest.mark.parametrize("cls", [HoldoutSearch, CVSearch])
def test_every_constructor_parameter_is_stored_unchanged(cls):
    import inspect

    sentinels = {
        name: object()
        for name, p in inspect.signature(cls.__init__).parameters.items()
        if name != "self"
    }
    est = cls(*[sentinels.pop(k) for k in ("estimator",
                                           "param_distributions")],
              **sentinels)
    for name, value in sentinels.items():
        assert getattr(est, name) is value, name


def test_hposearchcv_is_gone():
    with pytest.raises(ImportError):
        from hpo_template import HPOSearchCV  # noqa: F401
