"""Tests for trial thread limits and effective-thread recording
(tasks 4.1-4.4, spec/trial-resources)."""

import json
import os

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler

from hpo_template import tracking
from hpo_template.search import HoldoutSearch
from hpo_template.stepwise import StepwisePipeline
from tests.conftest import make_tiny_frame

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class _EnvProbeRegressor(BaseEstimator, RegressorMixin):
    """Records the thread env vars it saw when the trial unpickled it."""

    def __init__(self, log_path=None):
        self.log_path = log_path

    def __setstate__(self, state):
        super().__setstate__(state)
        with open(self.log_path, "a") as f:
            f.write(json.dumps({k: os.environ.get(k) for k in THREAD_VARS})
                    + "\n")

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def make_search(tmp_path, name, estimator, **kw):
    from optuna.distributions import CategoricalDistribution

    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X, y = df[["x1", "x2"]], df["y"]
    log_path = kw.pop("probe_log_path", None)
    space = kw.pop("space", None)
    params = dict(
        estimator=estimator,
        param_distributions=(
            {"model__log_path": CategoricalDistribution([str(log_path)])}
            if log_path else (space or {})
        ),
        validation=0.25,
        enable_pruning=False,
        scoring="neg_root_mean_squared_error",
        n_trials=2,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name=name,
        resources_per_trial={"cpu": kw.pop("cpu", 2)},
        max_concurrent_trials=2,
    )
    params.update(kw)
    return HoldoutSearch(**params), X, y


# --- 4.1 thread environment before unpickling; actor reuse ------------------------


@pytest.mark.slow
def test_trial_unpickles_estimator_after_setting_thread_env(tmp_path):
    log_path = tmp_path / "env.jsonl"
    search, X, y = make_search(
        tmp_path, "env_probe",
        StepwisePipeline([("model", _EnvProbeRegressor(log_path=str(log_path)))]),
        cpu=2, probe_log_path=log_path,
    )
    search.fit(X, y)
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(entries) == 2  # one unpickle per trial
    for entry in entries:
        assert entry == {k: "2" for k in THREAD_VARS}


@pytest.mark.slow
def test_tune_config_disables_actor_reuse(tmp_path, monkeypatch):
    from ray import tune

    captured = {}

    class SpyTuner(tune.Tuner):
        def __init__(self, trainable, *, tune_config, **kwargs):
            captured["reuse_actors"] = tune_config.reuse_actors
            super().__init__(trainable, tune_config=tune_config, **kwargs)

    monkeypatch.setattr(tune, "Tuner", SpyTuner)
    search, X, y = make_search(
        tmp_path, "no_reuse",
        StepwisePipeline([("model", _EnvProbeRegressor(
            log_path=str(tmp_path / "env2.jsonl")))]),
        probe_log_path=tmp_path / "env2.jsonl",
    )
    search.fit(X, y)
    assert captured["reuse_actors"] is False


# --- 4.2 spike S3: torch sized by the environment ---------------------------------


class TorchStepRegressor(BaseEstimator, RegressorMixin):
    """Step-protocol estimator on a tiny torch model; one epoch per step.

    Records torch's effective intra-op thread count at the first step, so
    the session tests can assert the reservation reached the library.
    """

    def __init__(self, log_path=None, max_epochs=None, patience=None,
                 overshoot_threads=None):
        self.log_path = log_path
        self.max_epochs = max_epochs
        self.patience = patience
        self.overshoot_threads = overshoot_threads

    def _model(self, n_features):
        import torch.nn

        if not hasattr(self, "_net"):
            torch.manual_seed(0)
            self._net = torch.nn.Linear(n_features, 1)
            self._opt = torch.optim.SGD(self._net.parameters(), lr=0.1)
        return self._net

    def fit_step(self, X, y):
        import torch

        if self.overshoot_threads:
            torch.set_num_threads(int(self.overshoot_threads))
        if self.log_path and not os.path.exists(self.log_path + ".done"):
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"torch_threads": torch.get_num_threads(),
                                    "env": os.environ.get("OMP_NUM_THREADS")})
                        + "\n")
            open(self.log_path + ".done", "w").close()
        Xb = torch.tensor(np.asarray(X, dtype=np.float32))
        target = torch.tensor(np.asarray(y, dtype=np.float32)).reshape(-1, 1)
        net = self._model(Xb.shape[1])
        self._opt.zero_grad()
        loss = ((net(Xb) - target) ** 2).mean()
        loss.backward()
        self._opt.step()
        if not hasattr(self, "step_count_"):
            self.step_count_ = 0
        self.step_count_ += 1

    def get_step_limit(self):
        return self.max_epochs

    def get_step_patience(self):
        return self.patience

    def fit(self, X, y):
        for _ in range(int(self.max_epochs or 5)):
            self.fit_step(X, y)
        return self

    def predict(self, X):
        import torch

        net = self._model(np.asarray(X).shape[1])
        with torch.no_grad():
            out = net(torch.tensor(np.asarray(X, dtype=np.float32)))
        return out.reshape(-1).numpy()


@pytest.mark.slow
def test_torch_threads_stay_within_the_reservation(tmp_path):
    """S3: with the env set before unpickling and fresh trial actors,
    torch's intra-op pool is sized to the reservation in every trial."""
    pytest.importorskip("torch")
    log_path = str(tmp_path / "torch_threads.jsonl")
    search, X, y = make_search(
        tmp_path, "torch_reservation",
        StepwisePipeline([
            ("scale", StandardScaler()),
            ("model", TorchStepRegressor(log_path=log_path, max_epochs=8)),
        ]),
        validation=0.25,
        enable_pruning=True,
        max_iter=8,
        grace_period=3,
        reduction_factor=2,
        n_trials=2,
        space={"model__log_path": __import__("optuna").distributions
               .CategoricalDistribution([log_path])},
    )
    search.fit(X, y)
    entries = [json.loads(line) for line in
               open(log_path).read().splitlines()]
    assert entries, "the torch estimator never recorded its thread count"
    for entry in entries:
        assert entry["env"] == "2"
        assert entry["torch_threads"] <= 2
    # the child runs record the counts, with no over-reservation warning
    for run in tracking.child_runs(search._client, search.parent_run_id_):
        snapshot = json.loads(run.data.tags[tracking.THREADS_TAG])
        assert snapshot["torch"] <= 2
        assert tracking.THREAD_WARNING_TAG not in run.data.tags


@pytest.mark.slow
def test_over_reservation_thread_count_records_a_warning(tmp_path):
    pytest.importorskip("torch")
    log_path = str(tmp_path / "torch_over.jsonl")
    search, X, y = make_search(
        tmp_path, "torch_over",
        StepwisePipeline([
            ("scale", StandardScaler()),
            ("model", TorchStepRegressor(log_path=log_path, max_epochs=4,
                                         overshoot_threads=8)),
        ]),
        validation=0.25,
        enable_pruning=True,
        max_iter=4,
        grace_period=2,
        reduction_factor=2,
        n_trials=1,
        space={"model__log_path": __import__("optuna").distributions
               .CategoricalDistribution([log_path])},
    )
    search.fit(X, y)
    (run,) = tracking.child_runs(search._client, search.parent_run_id_)
    snapshot = json.loads(run.data.tags[tracking.THREADS_TAG])
    assert snapshot["torch"] == 8  # torch's own count, and its OpenMP pool
    warning = run.data.tags[tracking.THREAD_WARNING_TAG]
    assert "8" in warning and "2-CPU" in warning
    assert "torch" in warning or "openmp" in warning


# --- 4.3 snapshots on pruned trials ------------------------------------------------

from lightgbm import LGBMRegressor  # noqa: E402
from optuna.distributions import FloatDistribution  # noqa: E402


def _lgbm_stepwise(tmp_path, name, n_trials=10, **kw):
    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X, y = df[["x1", "x2"]], df["y"]
    params = dict(
        estimator=StepwisePipeline([
            ("scale", StandardScaler()),
            ("model", LGBMRegressor(n_estimators=30, n_jobs=1,
                                    min_child_samples=1, verbosity=-1)),
        ]),
        param_distributions={
            "model__learning_rate": FloatDistribution(0.01, 0.3, log=True),
        },
        validation=0.25,
        scoring="neg_root_mean_squared_error",
        n_trials=n_trials,
        enable_pruning=True,
        max_iter=30,
        grace_period=5,
        reduction_factor=2,
        n_startup_trials=6,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name=name,
        resources_per_trial={"cpu": 2},
        max_concurrent_trials=4,
    )
    params.update(kw)
    return HoldoutSearch(**params), X, y


@pytest.mark.slow
def test_pruned_trial_child_run_keeps_last_step_thread_snapshot(tmp_path):
    """A pruned step-wise trial records the effective-thread snapshot from
    its last landed step report — no post-pruning report exists (ASHA
    tears the session down inside tune.report)."""
    search, X, y = _lgbm_stepwise(tmp_path, "pruned_threads")
    search.fit(X, y)
    runs = tracking.child_runs(search._client, search.parent_run_id_)
    assert runs
    pruned = [r for r in runs
              if r.data.tags.get("hpo.outcome") == "pruned"]
    assert pruned, "expected at least one pruned trial"
    for run in runs:
        assert tracking.THREADS_TAG in run.data.tags
        snapshot = json.loads(run.data.tags[tracking.THREADS_TAG])
        assert snapshot["openmp"] <= 2
    for run in pruned:
        # the snapshot came from a landed step report, not a final report
        assert tracking.THREAD_WARNING_TAG not in run.data.tags


# --- 4.3 unit: the tag logic --------------------------------------------------------


def test_thread_tags_within_and_above_the_reservation():
    within = tracking.thread_tags({"openmp": 2, "torch": 2}, 2)
    assert json.loads(within[tracking.THREADS_TAG]) == {"openmp": 2, "torch": 2}
    assert tracking.THREAD_WARNING_TAG not in within

    above = tracking.thread_tags({"openmp": 2, "torch": 8}, 2)
    warning = above[tracking.THREAD_WARNING_TAG]
    assert "torch" in warning and "8" in warning and "2-CPU" in warning
    # the worst library is named
    above_multi = tracking.thread_tags({"torch": 8, "mkl": 16}, 2)
    assert "mkl" in above_multi[tracking.THREAD_WARNING_TAG]

    no_budget = tracking.thread_tags({"openmp": 64}, None)
    assert tracking.THREAD_WARNING_TAG not in no_budget
