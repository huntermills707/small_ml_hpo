"""GPU support without a GPU: settings, resolution, scheduling, recording.

The ``slow`` tests run real searches on a Ray instance that advertises fake
GPUs (``ray.init(num_gpus=...)``), which is enough for scheduling, device
visibility and what is recorded; XGBoost falls back to CPU there. Real-device
behaviour is covered by test_gpu_device.py.
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import ray
from lightgbm import LGBMRegressor
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template import CVSearch, HoldoutSearch, StepwisePipeline
from hpo_template import devices, stepwise, tracking
from tests.conftest import make_tiny_xy

xgb = pytest.importorskip("xgboost")
XGBRegressor = xgb.XGBRegressor


def store(tmp_path, **kw):
    return dict(
        scoring="neg_root_mean_squared_error", random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="gpu", storage_path=str(tmp_path / "ray"), **kw,
    )


def pipe(final):
    return StepwisePipeline([("scale", StandardScaler()), ("model", final)])


def children(search):
    return tracking.child_runs(search._client, search.parent_run_id_)


def parent(search):
    return search._client.get_run(search.parent_run_id_).data


class DeviceNet(RegressorMixin, BaseEstimator):
    """A protocol estimator that logs its ``device_params`` calls and the
    device it was given when it trained."""

    def __init__(self, log=None, device=None, alpha=1.0):
        self.log = log
        self.device = device
        self.alpha = alpha

    def _write(self, **entry):
        with open(self.log, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), **entry}) + "\n")

    def device_params(self, gpu):
        self._write(gpu=gpu)
        return {"device": "fake-gpu" if gpu else "fake-cpu"}

    def fit_step(self, X, y):
        self._write(trained=self.device)
        self.mean_ = float(np.mean(y))

    def fit(self, X, y):
        self.fit_step(X, y)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def entries(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


# --- recognised settings and their rejection (task 3.1) ------------------------------


@pytest.mark.parametrize("value", ["cuda", "cuda:1", "gpu", "gpu:0"])
def test_xgboost_gpu_values_are_recognised(value):
    assert devices.gpu_settings(XGBRegressor(device=value)) == {"device": value}


@pytest.mark.parametrize("value", [None, "cpu", "sycl:gpu"])
def test_other_xgboost_devices_are_not_gpu_settings(value):
    assert devices.gpu_settings(XGBRegressor(device=value)) == {}


@pytest.mark.parametrize("name", ["device", "device_type"])
def test_lightgbm_setting_recognised_in_a_pipeline(name):
    est = Pipeline([("outer", Pipeline([
        ("model", LGBMRegressor(**{name: "cuda"}))]))])
    assert devices.gpu_settings(est) == {f"outer__model__{name}": "cuda"}


def test_device_parameters_of_other_estimators_are_not_recognised():
    assert devices.gpu_settings(DeviceNet(device="cuda")) == {}


def test_skorch_recipe_setting_recognised():
    torch = pytest.importorskip("torch")
    from tests.test_nn_recipes import make_skorch_net

    assert devices.gpu_settings(make_skorch_net()) == {}
    for value in ("cuda:0", torch.device("cuda")):
        assert devices.gpu_settings(make_skorch_net(device=value)) == {
            "device": value}


@pytest.mark.parametrize("estimator, space, defaults", [
    (pipe(XGBRegressor(device="cuda")), {}, None),
    (pipe(LGBMRegressor(device_type="cuda")), {}, None),
    (pipe(XGBRegressor()),
     {"model__device": CategoricalDistribution(["cpu", "cuda"])}, None),
    (pipe(XGBRegressor()),
     {"model__device": CategoricalDistribution(["cpu", "cuda"])},
     {"model__device": "cuda"}),
])
def test_gpu_setting_without_reservation_records_nothing(
        tmp_path, estimator, space, defaults):
    search = HoldoutSearch(estimator, space, param_defaults=defaults,
                           resources_per_trial={"cpu": 2}, **store(tmp_path))
    with pytest.raises(ValueError, match="model__device.*\"gpu\" in "
                                         "resources_per_trial"):
        search.fit(*make_tiny_xy())
    client = tracking.make_client(search.tracking_uri)
    assert client.get_experiment_by_name("gpu") is None


def test_gpu_setting_in_param_defaults_is_named():
    with pytest.raises(ValueError, match="in param_defaults"):
        devices.reject_gpu_settings(XGBRegressor(), {}, {"device": "cuda"})


@pytest.mark.parametrize("given, resolved", [
    (0, 0), (0.5, 0.5), (1, 1), (2, 2), (1.0, 1), (0.0001, 0.0001),
    (10**1000, 10**1000),  # valid; the feasibility check rejects it
])
def test_gpu_counts_accepted_and_parameter_kept(given, resolved):
    search = HoldoutSearch(Ridge(), {}, resources_per_trial={"gpu": given})
    search._validate_parameters()
    assert search._resolved_resources == {"cpu": 1, "gpu": resolved}
    assert search.get_params()["resources_per_trial"] == {"gpu": given}


# --- adapter device resolution (tasks 3.2, 3.3, 3.5) ----------------------------------


@pytest.mark.parametrize("device, gpu, expected", [
    (None, True, {"device": "cuda"}),
    ("cpu", True, {}),
    ("cuda:1", True, {}),
    (None, False, {}),
    ("cpu", False, {}),
    ("cuda", False, {"device": "cpu"}),
    ("gpu:0", False, {"device": "cpu"}),
])
def test_xgboost_adapter_resolves_devices(device, gpu, expected):
    final = XGBRegressor(device=device)
    adapter = stepwise.resolve_step_adapter(final)
    assert adapter.resolves_device(final)
    assert adapter.resolve_device(final, gpu) == expected
    assert final.device == device  # only returned, never applied
    placed = clone(clone(final).set_params(**expected))
    assert placed.device == expected.get("device", device)


@pytest.mark.parametrize("final", [LGBMRegressor(), Ridge()])
def test_adapters_without_device_resolution(final):
    adapter = stepwise.resolve_step_adapter(final) or stepwise.StepAdapter()
    assert not adapter.resolves_device(final)
    assert adapter.resolve_device(final, True) == {}


def test_protocol_adapter_uses_the_optional_device_method(tmp_path):
    from tests.test_trial_threads import TorchStepRegressor

    final = DeviceNet(log=str(tmp_path / "log"))
    adapter = stepwise.resolve_step_adapter(final)
    adapter.prepare_trial(final, {"cpu": 1, "gpu": 1})
    assert not (tmp_path / "log").exists()
    assert adapter.resolve_device(final, True) == {"device": "fake-gpu"}
    assert [e["gpu"] for e in entries(tmp_path / "log")] == [True]
    without = TorchStepRegressor()
    assert not adapter.resolves_device(without)
    assert adapter.resolve_device(without, True) == {}


def test_skorch_recipe_device_params():
    torch = pytest.importorskip("torch")
    from tests.test_nn_recipes import make_skorch_net

    assert make_skorch_net().get_params()["device"] is None
    assert make_skorch_net().device_params(gpu=True) == {"device": "cuda"}
    assert make_skorch_net().device_params(gpu=False) == {}
    assert make_skorch_net(device="cpu").device_params(gpu=True) == {}
    for device in ("cuda", torch.device("cuda")):
        net = make_skorch_net(device=device)
        assert net.device_params(gpu=True) == {}
        assert net.device_params(gpu=False) == {"device": "cpu"}


def test_skorch_recipe_device_stays_unset_through_pickling():
    """Trials receive the net pickled; skorch itself would turn an unset
    device into an explicit "cpu", which then wins over the GPU."""
    import pickle

    pytest.importorskip("torch")
    from tests.test_nn_recipes import make_skorch_net, recipe_data

    X, y = (a.astype("float32") for a in recipe_data())
    fitted = make_skorch_net().fit(X, y)
    for net in (make_skorch_net(), fitted, make_skorch_net(device="cpu")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = pickle.loads(pickle.dumps(net))
        assert loaded.device == net.device
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(fitted)).predict(X), fitted.predict(X))


@pytest.mark.parametrize("gpu, estimator, expected", [
    (1, XGBRegressor(), "xgboost"),
    (1, Pipeline([("model", DeviceNet())]), "step-protocol"),
    (1, pipe(Pipeline([("model", XGBRegressor())])), "xgboost"),
    (1, Ridge(), None),
    (0, XGBRegressor(), None),
    (0, pipe(Pipeline([("model", XGBRegressor())])), None),
])
def test_step_adapter_matched_for_every_final_in_gpu_sessions(
        tmp_path, monkeypatch, gpu, estimator, expected):
    class Stop(Exception):
        pass

    def run_tuning(**kwargs):
        seen.append(kwargs["step_adapter"])
        raise Stop

    seen = []
    monkeypatch.setattr("hpo_template.cluster.connect", lambda address: "x")
    monkeypatch.setattr("hpo_template.cluster.check_feasible", lambda r: None)
    monkeypatch.setattr("hpo_template.cluster.alive_nodes", lambda: [])
    monkeypatch.setattr("hpo_template.tuning.run_tuning", run_tuning)
    search = CVSearch(estimator, {}, cv=2,
                      resources_per_trial={"cpu": 1, "gpu": gpu},
                      **store(tmp_path))
    with pytest.raises(Stop):
        search.fit(*make_tiny_xy())
    assert [getattr(a, "name", None) for a in seen] == [expected]


# --- driver detection (task 5.1) ------------------------------------------------------


@pytest.mark.parametrize("count, expected", [(2, "cuda"), (0, "cpu")])
def test_driver_device_asks_torch_first(monkeypatch, count, expected):
    fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(devices, "_nvml_device_count",
                        lambda: pytest.fail("NVML asked although torch is here"))
    assert devices.driver_device() == expected


@pytest.mark.parametrize("visible, expected", [
    (None, "cuda"), ("0", "cuda"), ("1,0", "cuda"), ("", "cpu"), ("-1", "cpu"),
    ("98,99", "cpu"), ("1,99", "cuda"), ("99,1", "cpu"), ("GPU-1f2e", "cuda"),
])
def test_driver_device_falls_back_to_nvml(monkeypatch, visible, expected):
    import ctypes

    class FakeNvml:
        def nvmlInit_v2(self):
            return 0

        def nvmlDeviceGetCount_v2(self, ref):
            ref._obj.value = 2
            return 0

        def nvmlShutdown(self):
            return 0

    monkeypatch.setitem(sys.modules, "torch", None)  # not importable
    monkeypatch.setattr(ctypes, "CDLL", lambda name: FakeNvml())
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert devices.driver_device() == expected


@pytest.mark.parametrize("cuda_build, expected", [(True, "cuda"),
                                                  (False, "cpu")])
def test_xgboost_driver_device_ignores_a_cpu_only_torch(
        monkeypatch, cuda_build, expected):
    fake = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(devices, "_nvml_device_count", lambda: 1)
    monkeypatch.setattr(xgb, "build_info", lambda: {"USE_CUDA": cuda_build})
    assert devices.driver_device() == "cpu"
    assert devices.driver_device("xgboost") == expected
    final = XGBRegressor(device="cuda")
    trained = devices.train_on_driver(
        final, stepwise.resolve_step_adapter(final), lambda: final.device,
        "refit") if cuda_build else None
    if trained:  # left as configured, and no false "sees no GPU" warning
        assert (trained.result, trained.device, trained.warning) == (
            "cuda", "cuda", None)


def test_driver_device_without_torch_or_nvml_is_cpu(monkeypatch):
    import ctypes

    def missing(name):
        raise OSError(name)

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(ctypes, "CDLL", missing)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert devices.driver_device() == "cpu"


# --- training on the driver (task 5.2) ------------------------------------------------


@pytest.mark.parametrize("configured, driver, resolved, trained_with", [
    (None, "cuda", "cuda", "cuda"),
    ("cuda", "cpu", "cpu", "cpu"),
    (None, "cpu", "cpu", None),
    ("cpu", "cuda", "cpu", "cpu"),
])
def test_driver_training_keeps_xgboost_params_and_predicts(
        monkeypatch, configured, driver, resolved, trained_with):
    import pickle

    monkeypatch.setattr(devices, "driver_device", lambda *_: driver)
    X, y = make_tiny_xy()
    est = pipe(XGBRegressor(n_estimators=5, device=configured))
    seen = []

    def train():
        seen.append(est.steps[-1][1].device)
        return est.fit_with_length(X, y, 3)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # XGBoost's own no-GPU fallback
        trained = devices.train_on_driver(
            est, stepwise.resolve_step_adapter(XGBRegressor()), train, "refit")
    model = est.steps[-1][1]
    assert seen == [trained_with]
    assert trained.device == resolved
    assert model.get_params()["device"] == configured
    assert devices.device_snapshot(est) == {"xgboost": "cpu"}
    assert model.get_booster().num_boosted_rounds() == 3
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(est)).predict(X), est.predict(X))
    if configured == "cuda":
        assert "driver sees no GPU" in trained.warning
        assert "device='cuda'" in trained.warning
    else:
        assert trained.warning is None


def test_driver_training_reaches_a_nested_final_estimator(monkeypatch):
    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    X, y = make_tiny_xy()
    final = XGBRegressor(n_estimators=3, device="cuda")
    est = pipe(Pipeline([("scale", StandardScaler()), ("model", final)]))
    assert devices.final_estimator(est) is final
    trained = devices.train_on_driver(
        est, stepwise.resolve_step_adapter(final), lambda: est.fit(X, y),
        "refit")
    assert trained.device == "cpu" and trained.warning
    assert final.device == "cuda"
    assert devices.device_snapshot(est) == {"xgboost": "cpu"}
    est.predict(X)


def test_driver_training_without_an_adapter_resolves_nothing(monkeypatch):
    monkeypatch.setattr(devices, "driver_device",
                        lambda *_: pytest.fail("the driver was inspected"))
    X, y = make_tiny_xy()
    lgbm = LGBMRegressor(n_estimators=2, verbosity=-1)
    for adapter in (None, stepwise.resolve_step_adapter(lgbm)):
        trained = devices.train_on_driver(
            lgbm, adapter, lambda: lgbm.fit(X, y), "refit")
        assert (trained.device, trained.warning) == ("none", None)


def test_driver_training_restores_the_skorch_recipe(monkeypatch):
    pytest.importorskip("torch")
    from tests.test_nn_recipes import make_skorch_net, recipe_data

    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    X, y = recipe_data()
    X, y = X.astype("float32"), y.astype("float32")
    net = make_skorch_net(device="cuda")
    adapter = stepwise.resolve_step_adapter(net)
    trained = devices.train_on_driver(net, adapter, lambda: net.fit(X, y),
                                      "refit")
    assert trained.device == "cpu" and trained.warning
    assert net.get_params()["device"] == "cuda"
    assert devices.device_snapshot(net) == {"skorch": "cpu"}
    # still usable here, although it is configured for a GPU
    assert np.isfinite(net.predict(X)).all()
    net.partial_fit(X, y)
    assert net.get_params()["device"] == "cuda"


def test_skorch_recipe_without_parameters_predicts_after_a_fallback():
    """The module's device then comes from its buffers."""
    torch = pytest.importorskip("torch")
    from tests.test_nn_recipes import make_skorch_net, recipe_data

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.ones(2))

        def forward(self, x):
            return x.float() @ self.weight

    class LearnedScale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, y_pred, y_true):
            return ((self.scale * y_pred - y_true) ** 2).mean()

    X, y = (a.astype("float32") for a in recipe_data())
    net = make_skorch_net(module=Fixed, criterion=LearnedScale, device="cpu")
    net.fit(X, y)
    net.device = "cuda"  # what the driver restores after a CPU fallback
    np.testing.assert_allclose(net.predict(X), X.sum(axis=1), rtol=1e-4,
                               atol=1e-5)
    assert net.device == "cuda"


@pytest.mark.parametrize("configured, returned, recorded", [
    ("cpu", {}, "cpu"),
    ("cpu:0", {}, "cpu"),
    ("cuda", {}, "cuda"),
    (None, {}, "none"),
    (None, {"device": "cuda"}, "cuda"),
    (None, {"device": "cpu"}, "cpu"),
    (None, {"device": "fake-gpu"}, "cuda"),
])
def test_driver_records_where_a_protocol_estimator_was_placed(
        monkeypatch, configured, returned, recorded):
    class Net(DeviceNet):
        def device_params(self, gpu):
            return returned

    monkeypatch.setattr(devices, "driver_device", lambda *_: "cuda")
    net = Net(log=os.devnull, device=configured)
    X, y = make_tiny_xy()
    trained = devices.train_on_driver(
        net, stepwise.resolve_step_adapter(net), lambda: net.fit(X, y), "refit")
    assert trained.device == recorded
    assert net.device == configured


# --- the child-run tags (tasks 4.3, 4.4) ----------------------------------------------


@pytest.mark.parametrize("found, gpus, warned", [
    ({"lightgbm": "cpu"}, 1, True),
    ({"lightgbm": "cpu"}, 0.5, True),
    ({"lightgbm": "cpu"}, 0, False),
    ({"xgboost": "cuda"}, 1, False),
    ({"xgboost": "cuda", "lightgbm": "cpu"}, 1, False),
    ({"xgboost": "unknown"}, 1, False),
    ({}, 1, False),
])
def test_device_tags_warning_rule(found, gpus, warned):
    tags = tracking.device_tags(found, gpus)
    assert json.loads(tags[tracking.DEVICES_TAG]) == found
    warning = tags.get(tracking.DEVICE_WARNING_TAG)
    assert (warning is not None) is warned
    if warned:
        assert f"reserved {gpus:g} GPU" in warning and "on CPU" in warning


def test_device_tags_for_a_trial_that_never_reported():
    assert tracking.device_tags(None, 1) == {tracking.DEVICES_TAG: "unknown"}


# --- searches on fake GPUs (tasks 2.2, 2.4, 4.x, 5.x) ---------------------------------


# IDs no machine has: XGBoost must not find a real GPU behind a fake one.
NO_REAL_GPU = {"CUDA_VISIBLE_DEVICES": "98,99"}


@pytest.fixture
def fake_gpus(monkeypatch):
    """Start a Ray instance advertising ``n`` GPUs that do not exist."""
    started = []

    def start(n, **env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        ray.shutdown()
        ray.init(address="local", num_cpus=8, num_gpus=n,
                 include_dashboard=False)
        started.append(n)

    ray.shutdown()
    yield start
    ray.shutdown()


class OverlapProbe(RegressorMixin, BaseEstimator):
    """Records which GPUs a trial saw when it was unpickled, and how many
    trials were training at once. ``wait_for`` holds each trial until that
    many overlap (or 30 s pass), so the expected overlap cannot be missed."""

    def __init__(self, root=None, wait_for=1, alpha=0.0):
        self.root = root
        self.wait_for = wait_for
        self.alpha = alpha

    def __setstate__(self, state):
        super().__setstate__(state)
        self._visible = os.environ.get("CUDA_VISIBLE_DEVICES")

    def __sklearn_clone__(self):
        fresh = type(self)(**self.get_params())
        fresh._visible = getattr(self, "_visible", None)
        return fresh

    def fit(self, X, y):
        if not self.root:
            return self
        root = Path(self.root)
        active = root / f"active-{os.getpid()}"
        active.touch()
        deadline = time.time() + 30
        most = 0
        while True:
            most = max(most, len(list(root.glob("active-*"))))
            if most >= self.wait_for or time.time() > deadline:
                break
            time.sleep(0.05)
        for _ in range(20):  # keep overlapping, to catch one trial too many
            time.sleep(0.05)
            most = max(most, len(list(root.glob("active-*"))))
        active.unlink()
        (root / f"done-{os.getpid()}").write_text(
            json.dumps({"visible": self._visible, "most": most}))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def probe_overlap(tmp_path, resources, wait_for, n_trials=4):
    root = tmp_path / "probe"
    root.mkdir()
    search = HoldoutSearch(
        OverlapProbe(root=str(root), wait_for=wait_for),
        {"alpha": FloatDistribution(0, 1)}, enable_pruning=False,
        n_trials=n_trials, max_concurrent_trials=4, refit=False,
        resources_per_trial=resources, **store(tmp_path),
    )
    search.fit(*make_tiny_xy())
    done = [json.loads(p.read_text()) for p in root.glob("done-*")]
    assert len(done) == n_trials
    return search, done


@pytest.mark.slow
def test_whole_gpus_cap_concurrency_and_are_exclusive(tmp_path, fake_gpus):
    """Also under a cluster that stops Ray itself setting the variable."""
    fake_gpus(2, RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="1")
    search, done = probe_overlap(tmp_path, {"cpu": 1, "gpu": 1}, wait_for=2)
    assert max(d["most"] for d in done) == 2
    assert {d["visible"] for d in done} == {"0", "1"}
    # refit=False records no refit device
    assert "refit_device" not in parent(search).params


@pytest.mark.slow
def test_fractional_gpus_share_one_device(tmp_path, fake_gpus):
    fake_gpus(1)
    search, done = probe_overlap(tmp_path, {"cpu": 1, "gpu": 0.4}, wait_for=2)
    assert max(d["most"] for d in done) == 2
    assert {d["visible"] for d in done} == {"0"}
    assert json.loads(parent(search).params["resources_per_trial"]) == {
        "cpu": 1, "memory": 0, "gpu": 0.4}


@pytest.mark.slow
def test_trials_without_a_gpu_see_none(tmp_path, fake_gpus):
    fake_gpus(2, CUDA_VISIBLE_DEVICES="0,1")
    search, done = probe_overlap(tmp_path, {"cpu": 1}, wait_for=1, n_trials=2)
    assert {d["visible"] for d in done} == {""}
    assert json.loads(parent(search).params["resources_per_trial"])["gpu"] == 0


class LoggedXGB(XGBRegressor):
    """Appends the device it was asked to train on, once per fit."""

    def fit(self, X, y, **kw):
        with open(os.environ["GPU_TEST_LOG"], "a") as f:
            f.write(json.dumps({"device": self.device, "pid": os.getpid()})
                    + "\n")
        return super().fit(X, y, **kw)


XGB_SPACE = {"max_depth": IntDistribution(2, 4)}


@pytest.mark.slow
@pytest.mark.parametrize("configured", [None, "cpu"])
def test_every_fold_is_placed_and_the_config_is_not(
        tmp_path, fake_gpus, monkeypatch, configured):
    log = tmp_path / "log"
    fake_gpus(2, GPU_TEST_LOG=str(log), **NO_REAL_GPU)
    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    search = CVSearch(LoggedXGB(n_estimators=3, device=configured), XGB_SPACE,
                      cv=3, n_trials=2,
                      resources_per_trial={"cpu": 1, "gpu": 1},
                      **store(tmp_path))
    search.fit(*make_tiny_xy())
    trials = [e for e in entries(log) if e["pid"] != os.getpid()]
    refit = [e for e in entries(log) if e["pid"] == os.getpid()]
    assert [e["device"] for e in trials] == [configured or "cuda"] * 6
    assert [e["device"] for e in refit] == [configured]
    assert "device" not in search.best_params_
    assert search.best_estimator_.get_params()["device"] == configured
    assert parent(search).params["refit_device"] == "cpu"
    for run in children(search):
        assert "device" not in run.data.params
        # no real GPU here: XGBoost fell back, which must be visible
        assert json.loads(run.data.tags[tracking.DEVICES_TAG]) == {
            "xgboost": "cpu"}
        assert tracking.DEVICE_WARNING_TAG in run.data.tags


@pytest.mark.slow
def test_untried_champion_probe_and_refit_use_the_driver_device(
        tmp_path, fake_gpus, monkeypatch):
    fake_gpus(2)
    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    calls = []
    original = stepwise._XGBoostAdapter.resolve_device

    def spy(self, final, gpu):
        settings = original(self, final, gpu)
        calls.append((gpu, settings))
        return settings

    monkeypatch.setattr(stepwise._XGBoostAdapter, "resolve_device", spy)
    X, y = make_tiny_xy()

    def session(low, high):
        search = HoldoutSearch(
            pipe(XGBRegressor(n_estimators=6, device="cuda")),
            {"model__learning_rate": FloatDistribution(low, high)},
            n_trials=2, max_iter=6, grace_period=2, model_name="m",
            resources_per_trial={"cpu": 1, "gpu": 0.5}, **store(tmp_path),
        )
        with pytest.warns(UserWarning, match="driver sees no GPU"):
            search.fit(X, y)
        return search

    first = session(0.1, 0.2)
    first.promote(X, y)
    assert parent(first).params["promotion_refit_device"] == "none"
    second = session(0.1, 0.3)
    assert first.best_params_ not in second.cv_results_["params"]
    calls.clear()
    with pytest.warns(UserWarning, match="promotion refit trains on CPU"):
        second.promote(X, y)
    assert calls == [(False, {"device": "cpu"})] * 2  # the probe, the refit
    recorded = parent(second)
    assert recorded.params["refit_device"] == "cpu"
    assert recorded.params["promotion_refit_device"] == "cpu"
    recorded_warnings = recorded.tags[tracking.WARNING_TAG].split(" | ")
    assert len(recorded_warnings) == 2  # the refit's, and promotion's once
    assert second.best_estimator_.steps[-1][1].device == "cuda"
    second.predict(X)


@pytest.mark.slow
@pytest.mark.parametrize("gpu", [1, 0])
def test_protocol_device_method_called_only_in_gpu_sessions(
        tmp_path, fake_gpus, monkeypatch, gpu):
    fake_gpus(2)
    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    log = tmp_path / "log"
    search = CVSearch(DeviceNet(log=str(log)),
                      {"alpha": FloatDistribution(0, 1)}, cv=2, n_trials=2,
                      resources_per_trial={"cpu": 1, "gpu": gpu},
                      **store(tmp_path))
    search.fit(*make_tiny_xy())
    logged = entries(log)
    calls = [(e["gpu"], e["pid"] == os.getpid()) for e in logged if "gpu" in e]
    trained = [e["trained"] for e in logged if "trained" in e]
    if gpu:
        # once per trial with a GPU, then once for the refit without one
        assert calls == [(True, False)] * 2 + [(False, True)]
        assert trained == ["fake-gpu"] * 4 + ["fake-cpu"]
    else:
        assert calls == [] and trained == [None] * 5
    assert search.best_estimator_.device is None
    assert parent(search).params["refit_device"] == ("cpu" if gpu else "none")
    for run in children(search):
        assert json.loads(run.data.tags[tracking.DEVICES_TAG]) == {}
        assert tracking.DEVICE_WARNING_TAG not in run.data.tags


class RecordingAdapter(stepwise._XGBoostAdapter):
    name = "recording"

    def prepare_trial(self, final, resources):
        with open(os.environ["GPU_TEST_LOG"], "a") as f:
            f.write(json.dumps({"resources": resources, "pid": os.getpid()})
                    + "\n")
        super().prepare_trial(final, resources)


@pytest.mark.slow
def test_pruned_trials_keep_devices_and_setup_sees_the_reservation(
        tmp_path, fake_gpus, monkeypatch):
    log = tmp_path / "log"
    fake_gpus(2, GPU_TEST_LOG=str(log), **NO_REAL_GPU)
    monkeypatch.setattr(devices, "driver_device", lambda *_: "cpu")
    monkeypatch.setattr(stepwise, "_user_adapters", [RecordingAdapter()])
    search = HoldoutSearch(
        pipe(XGBRegressor(n_estimators=20)),
        {"model__learning_rate": FloatDistribution(0.001, 0.5, log=True)},
        n_trials=8, max_iter=20, grace_period=2, reduction_factor=2,
        resources_per_trial={"cpu": 2, "gpu": 1}, **store(tmp_path),
    )
    search.fit(*make_tiny_xy())
    logged = entries(log)
    assert [e["resources"] for e in logged] == [{"cpu": 2, "gpu": 1}] * 8
    assert os.getpid() not in {e["pid"] for e in logged}  # never the refit
    final = search.best_estimator_.steps[-1][1]
    assert final.n_jobs is None and final.device is None
    runs = children(search)
    assert "pruned" in {r.data.tags["hpo.outcome"] for r in runs}
    for run in runs:
        assert json.loads(run.data.tags[tracking.DEVICES_TAG]) == {
            "xgboost": "cpu"}


@pytest.mark.slow
def test_lightgbm_gpu_session_warns_and_failed_trials_are_unknown(
        tmp_path, fake_gpus):
    fake_gpus(2)
    search = CVSearch(
        LGBMRegressor(n_estimators=3, verbosity=-1),
        # a negative num_leaves makes LightGBM fail before any report
        {"num_leaves": CategoricalDistribution([4, -5])}, cv=2, n_trials=8,
        resources_per_trial={"cpu": 1, "gpu": 0.5}, **store(tmp_path),
    )
    search.fit(*make_tiny_xy())
    by_outcome = {}
    for run in children(search):
        by_outcome.setdefault(run.data.tags["hpo.outcome"], []).append(
            run.data.tags)
    assert set(by_outcome) == {"completed", "failed"}
    for tags in by_outcome["completed"]:
        assert json.loads(tags[tracking.DEVICES_TAG]) == {"lightgbm": "cpu"}
        assert "reserved 0.5 GPU" in tags[tracking.DEVICE_WARNING_TAG]
    for tags in by_outcome["failed"]:
        assert tags[tracking.DEVICES_TAG] == "unknown"
        assert tracking.DEVICE_WARNING_TAG not in tags
    assert parent(search).params["refit_device"] == "none"
