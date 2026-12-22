"""Real-device GPU tests (``pytest -m gpu``), skipped per library when it
cannot use a CUDA device. They need a machine with two GPUs for the
exclusivity test and one for the rest."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import ray
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.base import BaseEstimator, RegressorMixin

from hpo_template import CVSearch, HoldoutSearch, devices, stepwise, tracking
from tests.conftest import require_torch_cuda, require_xgboost_cuda
from tests.test_gpu import children, parent, pipe, store

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parent.parent
GPU = {"cpu": 2, "gpu": 1}


@pytest.fixture(scope="module", autouse=True)
def gpu_ray(ray_temp_dir):
    """A local Ray instance advertising the machine's real GPUs."""
    with pytest.MonkeyPatch.context() as patch:
        # workers import the recipes and test modules from the repository
        patch.setenv("PYTHONPATH", str(REPO))
        ray.shutdown()
        ray.init(address="local", include_dashboard=False)
        yield ray.get_runtime_context().gcs_address
        ray.shutdown()


def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2)).astype("float32")
    y = (2 * X[:, 0] - X[:, 1]).astype("float32")
    return X, y


def assert_trained_on(search, library, device):
    runs = children(search)
    assert runs
    for run in runs:
        assert json.loads(run.data.tags[tracking.DEVICES_TAG]) == {
            library: device}
        assert tracking.DEVICE_WARNING_TAG not in run.data.tags


def xgb_search(tmp_path, stepwise=True, device=None, low=0.05, **kw):
    from xgboost import XGBRegressor

    final = XGBRegressor(n_estimators=10, device=device)
    kw = {"n_trials": 2, "resources_per_trial": GPU, **store(tmp_path), **kw}
    if stepwise:
        return HoldoutSearch(
            pipe(final), {"model__learning_rate": FloatDistribution(low, 0.5)},
            max_iter=10, grace_period=2, **kw)
    return CVSearch(final, {"max_depth": IntDistribution(2, 4)}, cv=2, **kw)


def skorch_search(tmp_path, stepwise=True, device=None, low=0.01, **kw):
    from tests.test_nn_recipes import make_skorch_net

    net = make_skorch_net(device=device)
    kw = {"n_trials": 2, "resources_per_trial": GPU, **store(tmp_path), **kw}
    if stepwise:
        return HoldoutSearch(
            pipe(net), {"model__lr": FloatDistribution(low, 0.1)},
            max_iter=6, grace_period=2, **kw)
    return CVSearch(net, {"lr": FloatDistribution(low, 0.1)}, cv=2, **kw)


# --- trials (task 6.2) ----------------------------------------------------------------


@pytest.mark.parametrize("stepwise", [True, False])
def test_xgboost_trials_train_on_the_gpu(tmp_path, stepwise):
    require_xgboost_cuda()
    search = xgb_search(tmp_path, stepwise).fit(*data())
    assert_trained_on(search, "xgboost", "cuda")
    assert not any("device" in name for name in search.best_params_)


def test_nested_xgboost_trains_on_the_gpu(tmp_path):
    require_xgboost_cuda()
    from sklearn.pipeline import Pipeline
    from xgboost import XGBRegressor

    search = CVSearch(
        pipe(Pipeline([("inner", XGBRegressor(n_estimators=5))])),
        {"model__inner__max_depth": IntDistribution(2, 4)}, cv=2, n_trials=2,
        resources_per_trial=GPU, **store(tmp_path)).fit(*data())
    assert_trained_on(search, "xgboost", "cuda")
    assert parent(search).params["refit_device"] == "cuda"


@pytest.mark.parametrize("stepwise", [True, False])
def test_skorch_trials_train_on_the_gpu(tmp_path, stepwise):
    require_torch_cuda()
    search = skorch_search(tmp_path, stepwise).fit(*data())
    assert_trained_on(search, "skorch", "cuda")


def test_keras_trials_train_on_the_gpu(tmp_path):
    require_torch_cuda()
    from tests.test_nn_recipes import make_keras_net

    search = HoldoutSearch(
        pipe(make_keras_net(epochs=3)),
        {"model__batch_size": IntDistribution(16, 32)}, n_trials=2,
        max_iter=3, grace_period=1, refit=False, resources_per_trial=GPU,
        **store(tmp_path)).fit(*data())
    assert_trained_on(search, "keras", "cuda")


def test_two_trials_share_a_gpu(tmp_path):
    require_xgboost_cuda()
    search = xgb_search(
        tmp_path, n_trials=4, max_concurrent_trials=4,
        resources_per_trial={"cpu": 1, "gpu": 0.5}).fit(*data())
    assert_trained_on(search, "xgboost", "cuda")


# --- visibility (task 6.3) --------------------------------------------------------------


class BusProbe(RegressorMixin, BaseEstimator):
    """Writes the PCI bus IDs torch sees, holding the GPU until ``peers``
    trials have written theirs."""

    def __init__(self, root=None, peers=1, alpha=0.0):
        self.root = root
        self.peers = peers
        self.alpha = alpha

    def fit(self, X, y):
        import time

        import torch

        ids = [torch.cuda.get_device_properties(i).pci_bus_id
               for i in range(torch.cuda.device_count())]
        root = Path(self.root)
        (root / str(os.getpid())).write_text(json.dumps(ids))
        deadline = time.time() + 60
        while len(list(root.iterdir())) < self.peers:
            assert time.time() < deadline, "the trials never overlapped"
            time.sleep(0.1)
        return self

    def predict(self, X):
        return np.zeros(len(X))


def seen_buses(tmp_path, resources, peers):
    root = tmp_path / "buses"
    root.mkdir()
    HoldoutSearch(
        BusProbe(root=str(root), peers=peers),
        {"alpha": FloatDistribution(0, 1)}, enable_pruning=False, refit=False,
        n_trials=2, max_concurrent_trials=2, error_score="raise",
        resources_per_trial=resources, **store(tmp_path)).fit(*data())
    return [json.loads(p.read_text()) for p in root.iterdir()]


def test_concurrent_trials_use_different_physical_gpus(tmp_path):
    require_torch_cuda()
    if ray.cluster_resources().get("GPU", 0) < 2:
        pytest.skip("needs two GPUs")
    seen = seen_buses(tmp_path, GPU, peers=2)
    assert [len(ids) for ids in seen] == [1, 1]
    assert seen[0] != seen[1]


def test_trials_without_a_reservation_see_no_gpu(tmp_path):
    require_torch_cuda()
    assert seen_buses(tmp_path, {"cpu": 1}, peers=1) == [[], []]


# --- models trained on the driver (task 6.4) ----------------------------------------------


def check_driver_models(make, tmp_path, expected, device=None):
    """Two sessions, so the second refits (and probes) an untried champion."""
    X, y = data()
    first = make(tmp_path, device=device, low=0.05, model_name="m").fit(X, y)
    first.promote(X, y)
    second = make(tmp_path, device=device, low=0.04, model_name="m").fit(X, y)
    assert first.best_params_ not in list(second.cv_results_["params"])
    outcome = second.promote(X, y)
    assert outcome.champion_test is not None
    assert np.isfinite(second.predict(X)).all()
    assert np.isfinite(second.score(X, y))
    assert second.best_estimator_.steps[-1][1].get_params()["device"] \
        == device
    params = parent(second).params
    assert params["refit_device"] == expected
    assert params["promotion_refit_device"] == expected

    import mlflow

    promoted = mlflow.sklearn.load_model(
        f"models:/m/{outcome.champion_version}")
    assert np.isfinite(promoted.predict(X)).all()


def test_refitted_skorch_net_accepts_cuda_tensors(tmp_path):
    require_torch_cuda()
    import torch

    from tests.test_nn_recipes import make_skorch_net

    X, y = data()
    net = make_skorch_net()
    trained = devices.train_on_driver(
        net, stepwise.resolve_step_adapter(net), lambda: net.fit(X, y),
        "refit")
    assert trained.device == "cuda" and net.device is None
    np.testing.assert_allclose(net.predict(torch.from_numpy(X).to("cuda")),
                               net.predict(X), rtol=1e-5)


MAKERS = {"xgboost": (xgb_search, require_xgboost_cuda),
          "skorch": (skorch_search, require_torch_cuda)}


@pytest.mark.parametrize("library", list(MAKERS))
def test_driver_with_a_gpu(tmp_path, library):
    make, require = MAKERS[library]
    require()
    check_driver_models(make, tmp_path, "cuda")


@pytest.mark.parametrize("device", [None, "cuda"])
@pytest.mark.parametrize("library", list(MAKERS))
def test_driver_without_a_gpu(tmp_path, library, device, gpu_ray):
    """CUDA visibility is fixed once checked, so the GPU-less driver is a
    subprocess connected to this process's Ray instance."""
    MAKERS[library][1]()
    script = (
        "import sys, pathlib\n"
        "from tests.test_gpu_device import MAKERS, check_driver_models\n"
        "from hpo_template.devices import driver_device\n"
        "assert driver_device() == 'cpu'\n"
        f"check_driver_models(MAKERS[{library!r}][0], "
        f"pathlib.Path(sys.argv[1]), 'cpu', device={device!r})\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "RAY_ADDRESS": gpu_ray,
           "PYTHONPATH": str(REPO)}
    done = subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                          env=env, cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
