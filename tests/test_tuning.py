"""Tests for trainable.py and tuning.py (tasks 3.1-3.2)."""

from types import SimpleNamespace

import numpy as np
import pytest
from lightgbm import LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from ray import tune
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template.seeds import Candidate
from hpo_template.stepwise import StepwisePipeline
from hpo_template.tuning import (
    TrialRecorder,
    build_searcher,
    run_tuning,
)
from tests.conftest import good_config, make_tiny_frame

SCORER = get_scorer("neg_root_mean_squared_error")
DISTS = {
    "model__learning_rate": FloatDistribution(low=0.01, high=0.3, log=True),
    "model__num_leaves": IntDistribution(low=2, high=64),
    "model__reg_alpha": FloatDistribution(low=1e-8, high=10.0, log=True),
}


class _CheapRegressor(BaseEstimator, RegressorMixin):
    """Predicts the training mean; accepts the LightGBM names in DISTS."""

    def __init__(self, learning_rate=0.1, num_leaves=31, reg_alpha=0.0):
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.reg_alpha = reg_alpha

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def _cheap_estimator():
    return Pipeline([("model", _CheapRegressor())])


def _stepwise_estimator():
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(n_estimators=30, n_jobs=1,
                                min_child_samples=1, verbosity=-1)),
    ])


def _data():
    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X = df[["x1", "x2"]]
    y = df["y"]
    return X, y


def _cv_folds(X):
    return list(KFold(n_splits=3).split(X))


def _single_split(X):
    n = len(X)
    split = np.full(n, -1)
    split[int(n * 0.8):] = 0
    return list(PredefinedSplit(split).split(X))


def _candidate(config: dict, trial_id: str = "t1") -> Candidate:
    return Candidate(
        config=config, percentile=1.0, effective_score=1.0,
        session_id="s1", trial_id=trial_id, rank=1, age=0,
    )


def _run_config(tmp_path, name: str):
    return tune.RunConfig(storage_path=str(tmp_path), name=name, verbose=0)


def _tune(tmp_path, name, *, mode_run="fresh", seeds=(), n_trials=4,
          enable_pruning=False, max_iter=30, grace_period=10,
          reduction_factor=3, max_concurrent_trials=4, error_score=None,
          n_startup_trials=0, recorder_extra=None, scorer=SCORER,
          resources_per_trial=None):
    X, y = _data()
    folds = _single_split(X) if enable_pruning else _cv_folds(X)
    callbacks = list(recorder_extra or [])
    run_config = _run_config(tmp_path, name)
    run_config.callbacks = list(run_config.callbacks or []) + callbacks
    return run_tuning(
        mode_run=mode_run,
        # only stepwise trials need a model that trains in steps
        estimator=(_stepwise_estimator() if enable_pruning
                   else _cheap_estimator()),
        param_distributions=DISTS,
        X=X, y=y, folds=folds, scorer=scorer,
        n_trials=n_trials,
        seeds=list(seeds),
        n_startup_trials=n_startup_trials,
        sampler_seed=7,
        enable_pruning=enable_pruning,
        max_iter=max_iter,
        grace_period=grace_period,
        reduction_factor=reduction_factor,
        max_concurrent_trials=max_concurrent_trials,
        resources_per_trial=resources_per_trial,
        error_score=np.nan if error_score is None else error_score,
        run_config=run_config,
    )


# --- 3.1 single-fit path -----------------------------------------------------

@pytest.mark.slow
def test_single_fit_trials_complete_with_fold_scores(tmp_path):
    _, recorder = _tune(tmp_path, "single_fit", n_trials=3)
    records = recorder.records
    assert len(records) == 3
    for rec in records:
        assert rec.outcome(30) == "completed"
        assert rec.steps is None  # not a stepwise trial
        assert len(rec.split_scores) == 3
        assert rec.metric_value("score") == pytest.approx(
            float(np.mean(rec.split_scores))
        )
        assert rec.metric_value("score") < 0  # negated RMSE


@pytest.mark.slow
def test_stepwise_trials_report_steps_and_best_step(tmp_path):
    _, recorder = _tune(tmp_path, "stepwise", n_trials=2, enable_pruning=True,
                        max_iter=25, grace_period=25)
    for rec in recorder.records:
        assert rec.outcome(25) == "completed"
        assert rec.steps == 25  # no early stopping configured
        assert 1 <= rec.best_step <= 25
        reports = [r for r in rec.results if "steps" in r and "outcome" not in r]
        assert [r["steps"] for r in reports] == list(range(1, 26))


@pytest.mark.slow
def test_pruned_trial_recorded_as_pruned_not_failed(tmp_path):
    _, recorder = _tune(tmp_path, "prune", n_trials=10, enable_pruning=True,
                        max_iter=30, grace_period=5, reduction_factor=2,
                        n_startup_trials=6)
    outcomes = [r.outcome(30) for r in recorder.records]
    assert "pruned" in outcomes, f"expected a pruned trial, got {outcomes}"
    assert outcomes.count("completed") >= 1
    assert "failed" not in outcomes


class _FailingRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, fail: bool = True):
        self.fail = fail

    def fit(self, X, y):
        raise RuntimeError("boom")

    def predict(self, X):
        return np.zeros(len(X))


@pytest.mark.slow
def test_failing_trial_recorded_failed_with_nan_error_score(tmp_path):
    X, y = _data()
    _, recorder = run_tuning(
        mode_run="fresh",
        estimator=Pipeline([("model", _FailingRegressor())]),
        param_distributions={"model__fail": __import__("optuna").distributions
                             .CategoricalDistribution(choices=(True,))},
        X=X, y=y, folds=_cv_folds(X), scorer=SCORER,
        n_trials=2, seeds=[], n_startup_trials=0, sampler_seed=1,
        enable_pruning=False, max_iter=10, error_score=np.nan,
        run_config=_run_config(tmp_path, "failing"),
    )
    for rec in recorder.records:
        assert rec.outcome(10) == "failed"
        assert rec.metric_value("score") != rec.metric_value("score")  # NaN


@pytest.mark.slow
def test_error_score_raise_fails_the_run(tmp_path):
    X, y = _data()
    with pytest.raises(RuntimeError, match="error_score='raise'"):
        run_tuning(
            mode_run="fresh",
            estimator=Pipeline([("model", _FailingRegressor())]),
            param_distributions={"model__fail": __import__("optuna").distributions
                                 .CategoricalDistribution(choices=(True,))},
            X=X, y=y, folds=_cv_folds(X), scorer=SCORER,
            n_trials=1, seeds=[], n_startup_trials=0, sampler_seed=1,
            enable_pruning=False, max_iter=10, error_score="raise",
            run_config=_run_config(tmp_path, "raise"),
        )


# --- 3.2 ordering, greedy, concurrency -----------------------------------------

def test_searcher_startup_threshold_counts_seeds_and_m():
    seeds = [_candidate(good_config()), _candidate(good_config(lr=0.08), "t2")]
    searcher = build_searcher(DISTS, seeds, m=3, seed=1)
    # proposal-based startup (design D3): seeds + m random, then guided
    assert searcher._sampler._startup_proposals == 2 + 3
    assert searcher._sampler._constant_liar
    assert searcher._points_to_evaluate == [c.config for c in seeds]


def test_failed_placeholder_scores_do_not_become_optuna_observations():
    from optuna.trial import TrialState

    searcher = build_searcher(DISTS, [], m=0, seed=1)
    searcher.suggest("failed")
    searcher.on_trial_complete(
        "failed", {"score": 1.0, "outcome": "failed"}
    )
    failed = searcher._ot_study.trials[-1]
    assert failed.state == TrialState.FAIL
    assert failed.values is None

    searcher.suggest("completed")
    searcher.on_trial_complete(
        "completed", {"score": -2.0, "outcome": "completed"}
    )
    completed = searcher._ot_study.trials[-1]
    assert completed.state == TrialState.COMPLETE
    assert completed.values == [-2.0]


@pytest.mark.slow
def test_greedy_runs_exactly_the_seeds_unpruned(tmp_path):
    seed_cfgs = [good_config(), good_config(lr=0.08, leaves=12),
                 good_config(lr=0.03)]
    seeds = [_candidate(c, f"t{i}") for i, c in enumerate(seed_cfgs)]
    _, recorder = _tune(tmp_path, "greedy", mode_run="greedy", seeds=seeds,
                        enable_pruning=True, max_iter=30)
    records = recorder.records
    assert len(records) == 3
    assert sorted(tuple(sorted(r.config.items())) for r in records) == \
        sorted(tuple(sorted(c.items())) for c in seed_cfgs)
    for r in records:
        assert r.outcome(30) == "completed"  # never pruned, even with ASHA off
        assert r.steps == 30  # ran to its own stopping rule


def test_error_before_start_creates_one_failed_record():
    recorder = TrialRecorder()
    trial = SimpleNamespace(trial_id="abc123", config=good_config())
    recorder.on_trial_error(0, [], trial)
    recorder.on_trial_start(0, [], trial)
    assert len(recorder.records) == 1
    assert recorder.records[0].outcome(30) == "failed"


def test_outcome_without_a_step_budget():
    """max_iter=None (cross-validation sessions, or pruning disabled): the
    step comparison is never reached, so classification works without a
    budget."""
    from hpo_template.tuning import TrialRecord

    reported = TrialRecord(trial_id="a", number=0, config={})
    reported.results.append({"score": -1.0, "outcome": "completed"})
    assert reported.outcome(None) == "completed"

    # a pre-fit clone/set_params failure: Ray records an error, no report
    errored = TrialRecord(trial_id="b", number=1, config={}, error=True)
    assert errored.outcome(None) == "failed"

    # cut off before its final report (e.g. an interrupted run returning
    # partial results): failed, not compared against a budget
    cut_off = TrialRecord(trial_id="c", number=2, config={})
    cut_off.results.append({"score": -1.0})
    assert cut_off.outcome(None) == "failed"


def test_startup_boundary_under_simulated_concurrency():
    """Optuna's stock n_startup_trials counts completions, so at concurrency
    K up to K-1 extra random trials slip in. The startup gate here is
    proposal-based: guided search must begin exactly at the boundary."""
    seeds = [_candidate(good_config()), _candidate(good_config(lr=0.08, leaves=12), "t2")]
    good_results = [-10, -12, -9, -11, -8, -13, -9.5, -10.5]
    bad_results = [-50, -48, -51, -49, -52, -47, -50.5, -49.5]

    def drive(results, batch: int):
        searcher = build_searcher(DISTS, seeds, m=2, seed=11)
        configs = []
        pending = []
        for i, result in enumerate(results):
            tid = f"t{i:05d}"
            configs.append(dict(searcher.suggest(tid)))
            pending.append((tid, result))
            if len(pending) >= batch:
                for ptid, pr in pending:
                    searcher.on_trial_complete(ptid, {"score": pr,
                                                      "training_iteration": 1})
                pending = []
        return configs

    for batch in (1, 2, 4):  # concurrency 1, 2, 4
        good = drive(good_results, batch)
        bad = drive(bad_results, batch)
        assert good[0] == seeds[0].config and good[1] == seeds[1].config
        # positions 2..3 are the m random startup trials, result-independent
        assert good[2] == bad[2] and good[3] == bad[3]
        assert good[2] not in (seeds[0].config, seeds[1].config)
        # guided search begins at position len(seeds)+m == 4 in every case
        assert good[4] != bad[4], f"guided search not active at boundary (batch={batch})"
        assert good[5] != bad[5]


def test_startup_trials_are_seeds_then_random_then_tpe():
    seeds = [_candidate(good_config()), _candidate(good_config(lr=0.08, leaves=12), "t2")]
    good_results = [-10, -12, -9, -11, -8, -13, -9.5, -10.5, -8.5, -11.5, -9.8, -10.2]
    bad_results = [-50, -48, -51, -49, -52, -47, -50.5, -49.5, -52.5, -48.5, -50.2, -49.8]

    def drive(results):
        searcher = build_searcher(DISTS, seeds, m=2, seed=7)
        configs = []
        for i, result in enumerate(results):
            tid = f"ray_{i:05d}"
            configs.append(dict(searcher.suggest(tid)))
            searcher.on_trial_complete(tid, {"score": result,
                                             "training_iteration": 1})
        return configs

    good = drive(good_results)
    bad = drive(bad_results)
    assert good[0] == seeds[0].config
    assert good[1] == seeds[1].config
    assert good[2] == bad[2] and good[3] == bad[3]  # random startup ignores results
    assert good[2] not in (seeds[0].config, seeds[1].config)
    assert good[-1] != bad[-1]  # guided search responds to trial results
    assert good[-2] != bad[-2]


class _ConcurrencyProbe(tune.Callback):
    def __init__(self):
        self.active = 0
        self.max_active = 0

    def on_trial_start(self, iteration, trials, trial, **info):
        self.active += 1
        self.max_active = max(self.max_active, self.active)

    def on_trial_complete(self, iteration, trials, trial, **info):
        self.active -= 1

    def on_trial_error(self, iteration, trials, trial, **info):
        self.active -= 1


@pytest.mark.slow
def test_max_concurrent_trials_caps_overlap(tmp_path):
    probe = _ConcurrencyProbe()
    _, recorder = _tune(tmp_path, "concurrency", n_trials=6,
                        max_concurrent_trials=2, recorder_extra=[probe])
    assert len(recorder.records) == 6
    assert probe.max_active <= 2


# --- trial resources and placement (trial-resources spec) ------------------------

@pytest.mark.slow
def test_trial_reservation_equals_resolved_resources(tmp_path, monkeypatch):
    captured = []
    real_with_resources = tune.with_resources

    def spy(trainable, resources):
        captured.append(dict(resources))
        return real_with_resources(trainable, resources)

    monkeypatch.setattr("ray.tune.with_resources", spy)
    _tune(tmp_path, "reserved", n_trials=1,
          resources_per_trial={"cpu": 2, "memory": 10**9})
    assert captured == [{"cpu": 2, "memory": 10**9}]


@pytest.mark.slow
def test_default_reservation_is_one_cpu(tmp_path, monkeypatch):
    captured = []
    real_with_resources = tune.with_resources

    def spy(trainable, resources):
        captured.append(dict(resources))
        return real_with_resources(trainable, resources)

    monkeypatch.setattr("ray.tune.with_resources", spy)
    _tune(tmp_path, "default_reserved", n_trials=1)
    assert captured == [{"cpu": 1}]


@pytest.mark.slow
def test_every_recorded_result_carries_the_node_id(tmp_path):
    _, recorder = _tune(tmp_path, "node_id", n_trials=2)
    assert recorder.records
    for rec in recorder.records:
        assert rec.results
        assert all(result.get("node_id") for result in rec.results)


@pytest.mark.slow
def test_failure_results_carry_the_node_id(tmp_path):
    X, y = _data()
    _, recorder = run_tuning(
        mode_run="fresh",
        estimator=Pipeline([("model", _FailingRegressor())]),
        param_distributions={"model__fail": __import__("optuna").distributions
                             .CategoricalDistribution(choices=(True,))},
        X=X, y=y, folds=_cv_folds(X), scorer=SCORER,
        n_trials=1, seeds=[], n_startup_trials=0, sampler_seed=1,
        enable_pruning=False, max_iter=10, error_score=np.nan,
        run_config=_run_config(tmp_path, "failing_node"),
    )
    (rec,) = recorder.records
    assert rec.outcome(10) == "failed"
    assert all(result.get("node_id") for result in rec.results)


def test_trial_thread_defaults_resolve_only_unset_lightgbm_n_jobs():
    """LightGBM's n_jobs=None means 'every physical core', overriding
    threadpool_limits; the trial clone resolves it to the reservation.
    Explicit settings and non-LightGBM n_jobs keep their meaning."""
    from hpo_template.trainable import _resolve_trial_thread_settings

    lgbm = LGBMRegressor()
    _resolve_trial_thread_settings(lgbm, 2)
    assert lgbm.get_params()["n_jobs"] == 2

    explicit = LGBMRegressor(n_jobs=1)
    _resolve_trial_thread_settings(explicit, 2)
    assert explicit.get_params()["n_jobs"] == 1

    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor()),
    ])
    _resolve_trial_thread_settings(pipe, 3)
    assert pipe.named_steps["model"].get_params()["n_jobs"] == 3

    from sklearn.ensemble import RandomForestRegressor

    forest = RandomForestRegressor(n_estimators=1)
    _resolve_trial_thread_settings(forest, 2)
    # joblib semantics: None already means one worker; leave it alone
    assert forest.get_params()["n_jobs"] is None


def test_lightgbm_detection_does_not_depend_on_private_hook(monkeypatch):
    """LightGBM estimators are recognized by type, so a rename of LightGBM's
    private _process_n_jobs can't silently disable the trial resolution."""
    import lightgbm

    from hpo_template.trainable import _resolve_trial_thread_settings

    monkeypatch.delattr(lightgbm.LGBMModel, "_process_n_jobs", raising=False)
    lgbm = LGBMRegressor()
    _resolve_trial_thread_settings(lgbm, 2)
    assert lgbm.get_params()["n_jobs"] == 2


@pytest.mark.slow
def test_full_length_stepwise_trial_records_best_score(tmp_path):
    """A trial that runs every step is stopped by ASHA at max_t; its recorded
    score must be the best step's, not the last."""
    _, recorder = _tune(tmp_path, "full_length", mode_run="warm",
                        seeds=[_candidate(good_config())], n_trials=1,
                        enable_pruning=True, max_iter=30, grace_period=30)
    rec = recorder.records[0]
    assert rec.outcome(30) == "completed"
    assert rec.steps == 30
    assert rec.best_step is not None and 1 <= rec.best_step <= 30
    stream = [r["score"] for r in rec.results if "score" in r]
    assert rec.metric_value("score") == max(stream)
    step_reports = [r for r in rec.results if "steps" in r and "outcome" not in r]
    best_report = max(step_reports, key=lambda r: r["score"])
    assert rec.best_step == best_report["steps"]


@pytest.mark.slow
def test_all_nan_stepwise_trial_recorded_failed(tmp_path):
    def nan_scorer(estimator, X, y):
        return float("nan")

    _, recorder = _tune(tmp_path, "nan_stepwise", n_trials=2,
                        enable_pruning=True, max_iter=10, grace_period=5,
                        scorer=nan_scorer)
    assert recorder.records
    for rec in recorder.records:
        assert rec.outcome(10) == "failed"


@pytest.mark.slow
def test_all_nan_single_fit_trial_recorded_failed(tmp_path):
    def nan_scorer(estimator, X, y):
        return float("nan")

    _, recorder = _tune(
        tmp_path, "nan_single_fit", n_trials=2, scorer=nan_scorer
    )
    assert recorder.records
    for rec in recorder.records:
        assert rec.outcome(30) == "failed"
        assert len(rec.split_scores) == 3
