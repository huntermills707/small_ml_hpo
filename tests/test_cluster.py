"""Tests for cluster.py (tasks 1.1, 2.1-2.2, 3.3, 4.2, specs/trial-resources)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import ray
from optuna.distributions import CategoricalDistribution
from sklearn.base import BaseEstimator, RegressorMixin

from hpo_template import cluster


# --- 1.1 size parser ------------------------------------------------------------

def test_parse_size_plain_integer_is_bytes():
    assert cluster.parse_size("1024") == 1024
    assert cluster.parse_size("0") == 0


def test_parse_size_si_suffixes_are_decimal():
    assert cluster.parse_size("512MB") == 512 * 10**6
    assert cluster.parse_size("4GB") == 4000000000
    assert cluster.parse_size("2KB") == 2000
    assert cluster.parse_size("1TB") == 10**12


def test_parse_size_iec_suffixes_are_binary():
    assert cluster.parse_size("4GiB") == 4294967296
    assert cluster.parse_size("1KiB") == 1024
    assert cluster.parse_size("2MiB") == 2 * 2**20
    assert cluster.parse_size("3TiB") == 3 * 2**40


def test_parse_size_is_case_insensitive_and_allows_space():
    assert cluster.parse_size("4gib") == 4 * 2**30
    assert cluster.parse_size("512 mb") == 512 * 10**6


@pytest.mark.parametrize("bad", ["4 gigs", "lots", "4GBs", "1.5GB", "-4GB", ""])
def test_parse_size_rejects_invalid_strings_naming_the_value(bad):
    with pytest.raises(ValueError, match=repr(bad) if bad else "invalid memory size"):
        cluster.parse_size(bad)


# --- 2.1 connect -----------------------------------------------------------------

@pytest.fixture()
def ray_stub(monkeypatch):
    """Ray replaced by a stub: not client-connected, not initialized."""
    stub = SimpleNamespace(init_calls=[])

    def fake_init(**kwargs):
        stub.init_calls.append(kwargs)

    monkeypatch.setattr(ray, "init", fake_init)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(
        ray, "get_runtime_context",
        lambda: SimpleNamespace(gcs_address="10.0.0.1:6379"),
    )
    monkeypatch.setattr(
        "ray.util.client.ray.is_connected", lambda: False
    )
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setattr(cluster, "_own_connection", None)
    return stub


def test_connect_reuses_existing_connection(ray_stub, monkeypatch):
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setenv("RAY_ADDRESS", "auto")  # not consulted either
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ray_address set: no warning
        address = cluster.connect(None)
    assert address == "10.0.0.1:6379"
    assert ray_stub.init_calls == []


def test_connect_rejects_ray_address_conflicting_with_existing_connection(
    ray_stub, monkeypatch
):
    # e.g. the user's own ray.init(...), or an earlier fit with no address
    monkeypatch.setattr(cluster, "_own_connection", None)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match=r"ray_address='auto' conflicts.*10\.0\.0\.1:6379"):
        cluster.connect("auto")
    assert ray_stub.init_calls == []


def test_connect_rejects_ray_address_after_connecting_with_another(
    ray_stub, monkeypatch
):
    monkeypatch.setattr(cluster, "_own_connection", None)
    cluster.connect(None)  # local instance made by connect itself
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="conflicts"):
        cluster.connect("auto")


def test_connect_reuses_its_own_connection_for_the_same_ray_address(
    ray_stub, monkeypatch
):
    # repeated notebook fits with the same ray_address keep working
    monkeypatch.setattr(cluster, "_own_connection", None)
    cluster.connect("192.168.1.10:6379")
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    assert cluster.connect("192.168.1.10:6379") == "10.0.0.1:6379"
    assert cluster.connect(None) == "10.0.0.1:6379"  # None reuses anything
    assert len(ray_stub.init_calls) == 1


def test_connect_rejects_existing_ray_client_connection(ray_stub, monkeypatch):
    monkeypatch.setattr("ray.util.client.ray.is_connected", lambda: True)
    with pytest.raises(ValueError, match="ray job submit"):
        cluster.connect(None)
    assert ray_stub.init_calls == []


def test_connect_parameter_takes_precedence_over_environment(ray_stub, monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "auto")
    address = cluster.connect("192.168.1.10:6379")
    assert address == "10.0.0.1:6379"
    (call,) = ray_stub.init_calls
    assert call["address"] == "192.168.1.10:6379"
    py_modules = call["runtime_env"]["py_modules"]
    assert len(py_modules) == 1 and py_modules[0].endswith("hpo_template")


def test_connect_falls_back_to_ray_address_env(ray_stub, monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "auto")
    cluster.connect(None)
    (call,) = ray_stub.init_calls
    assert call["address"] == "auto"
    assert "py_modules" in call["runtime_env"]


def test_connect_auto_uses_ray_address_env_like_ray_does(ray_stub, monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "192.168.1.10:6379")
    cluster.connect("auto")
    (call,) = ray_stub.init_calls
    assert call["address"] == "192.168.1.10:6379"


def test_connect_auto_rejects_ray_client_address_from_environment(
    ray_stub, monkeypatch
):
    # ray.init("auto") would follow RAY_ADDRESS into a Ray Client connection
    monkeypatch.setenv("RAY_ADDRESS", "ray://head:10001")
    with pytest.raises(ValueError, match="ray job submit"):
        cluster.connect("auto")
    assert ray_stub.init_calls == []


def test_connect_rejects_ray_client_address_from_environment(ray_stub, monkeypatch):
    monkeypatch.setenv("RAY_ADDRESS", "ray://head:10001")
    with pytest.raises(ValueError, match="ray job submit"):
        cluster.connect(None)
    assert ray_stub.init_calls == []


def test_connect_without_address_starts_a_local_instance(ray_stub):
    address = cluster.connect(None)
    assert address == "10.0.0.1:6379"
    (call,) = ray_stub.init_calls
    assert call == {"address": "local"}  # never plain ray.init(), no py_modules


# --- 2.2 feasibility check ---------------------------------------------------------

def _node(cpu: float, memory: float, alive: bool = True) -> dict:
    return {"Alive": alive, "Resources": {"CPU": cpu, "memory": memory}}


def test_check_feasible_passes_when_a_node_fits(monkeypatch):
    monkeypatch.setattr(
        ray, "nodes", lambda: [_node(2, 10**9), _node(8, 32 * 10**9)]
    )
    cluster.check_feasible({"cpu": 8, "memory": 16 * 10**9})


def test_check_feasible_ignores_dead_nodes(monkeypatch):
    monkeypatch.setattr(
        ray, "nodes", lambda: [_node(64, 10**12, alive=False), _node(4, 10**9)]
    )
    with pytest.raises(ValueError, match="most CPUs on any node is 4 "):
        cluster.check_feasible({"cpu": 16})


def test_check_feasible_names_request_and_largest_node(monkeypatch):
    monkeypatch.setattr(
        ray, "nodes", lambda: [_node(8, 32 * 10**9), _node(2, 10**9)]
    )
    with pytest.raises(ValueError) as exc:
        cluster.check_feasible({"cpu": 16, "memory": 4 * 10**9})
    message = str(exc.value)
    assert "16 CPU" in message
    assert str(4 * 10**9) in message
    assert "most CPUs on any node is 8 " in message


def test_check_feasible_reports_cpu_and_memory_maxima_separately(monkeypatch):
    # Neither node fits {"cpu": 8, "memory": 16GB}: one has the CPUs, the
    # other the memory. The error names each maximum, not one node's pair.
    monkeypatch.setattr(
        ray, "nodes", lambda: [_node(8, 4 * 10**9), _node(2, 64 * 10**9)]
    )
    with pytest.raises(ValueError) as exc:
        cluster.check_feasible({"cpu": 8, "memory": 16 * 10**9})
    message = str(exc.value)
    assert "most CPUs on any node is 8 " in message
    assert f"most memory is {64 * 10**9} bytes" in message


def test_check_feasible_with_no_alive_nodes(monkeypatch):
    monkeypatch.setattr(ray, "nodes", lambda: [_node(8, 10**9, alive=False)])
    with pytest.raises(ValueError, match="no alive nodes"):
        cluster.check_feasible({"cpu": 1})


# --- 4.2 shared-storage warning ----------------------------------------------------

def _big_node(node_id: str) -> dict:
    return {
        "Alive": True,
        "NodeID": node_id,
        "NodeManagerAddress": "10.0.0.1",
        "Resources": {"CPU": 64, "memory": 10**12},
    }


@pytest.mark.slow
def test_multi_node_local_storage_warns_and_tags_parent(tmp_path, monkeypatch):
    from hpo_template import tracking
    from tests.test_search import make_data, make_search

    monkeypatch.setattr(
        ray, "nodes", lambda: [_big_node("a"), _big_node("b")]
    )
    search = make_search(tmp_path, n_trials=1)
    with pytest.warns(UserWarning, match="local storage"):
        search.fit(*make_data())
    run = search._client.get_run(search.parent_run_id_)
    assert "local storage" in run.data.tags[tracking.WARNING_TAG]


def test_multi_node_shared_storage_does_not_warn(tmp_path, monkeypatch):
    from tests.test_search import make_search

    monkeypatch.setattr(
        ray, "nodes", lambda: [_big_node("a"), _big_node("b")]
    )
    search = make_search(tmp_path, storage_path="s3://bucket/ray-results")
    assert search._shared_storage_warning() is None


def test_single_node_local_storage_does_not_warn(tmp_path, monkeypatch):
    from tests.test_search import make_search

    monkeypatch.setattr(ray, "nodes", lambda: [_big_node("a")])
    search = make_search(tmp_path)
    assert search._shared_storage_warning() is None


# --- 3.3 trials across a (simulated) two-node cluster -------------------------------

class _RendezvousRegressor(BaseEstimator, RegressorMixin):
    """Blocks each trial's first fit until `parties` distinct Ray nodes arrive.

    max_concurrent_trials only caps overlap; this barrier forces it, so the
    two trials hold their 2-CPU reservations at the same time and must sit on
    different nodes. Bounded, so a scheduling bug fails the test instead of
    hanging it.
    """

    def __init__(self, rendezvous_dir=None, parties: int = 2,
                 timeout: float = 90.0):
        self.rendezvous_dir = rendezvous_dir
        self.parties = parties
        self.timeout = timeout

    def fit(self, X, y):
        import os
        import time
        from pathlib import Path

        try:
            ident = ray.get_runtime_context().get_node_id()
        except Exception:
            ident = f"pid-{os.getpid()}"  # e.g. the driver during refit
        directory = Path(self.rendezvous_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ident).touch()
        deadline = time.monotonic() + self.timeout
        while len(list(directory.iterdir())) < self.parties:
            if time.monotonic() >= deadline:
                # Fail loudly: continuing would let sequential trials pass
                # the overlap assertions.
                raise TimeoutError(
                    f"only {len(list(directory.iterdir()))} of "
                    f"{self.parties} nodes reached the rendezvous"
                )
            time.sleep(0.05)
        self._mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._mean)


@pytest.mark.slow
def test_trials_spread_across_two_simulated_nodes(tmp_path):
    """Two 2-CPU nodes, 2 CPUs per trial, concurrency 2: the two concurrent
    trials land on different nodes. Node identity comes from the recorded
    node_id (the simulated nodes share one IP)."""
    from ray.cluster_utils import Cluster

    from hpo_template import tracking
    from tests.test_search import make_data, make_search

    simulated = Cluster()
    try:
        # setup inside the try, so a failed add_node/wait still shuts down
        # any node already started
        simulated.add_node(num_cpus=2)
        simulated.add_node(num_cpus=2)
        simulated.wait_for_nodes()
        if ray.is_initialized():
            # Earlier tests may hold a local instance; the session must
            # connect to the simulated cluster instead.
            ray.shutdown()
        ray.init(address=simulated.address)
        rendezvous = tmp_path / "rendezvous"
        search = make_search(
            tmp_path,
            estimator=_RendezvousRegressor(),
            param_distributions={
                "rendezvous_dir": CategoricalDistribution([str(rendezvous)]),
            },
            n_trials=2,
            max_concurrent_trials=2,
            resources_per_trial={"cpu": 2},
        ).fit(*make_data())
        # the barrier released: both nodes were occupied at the same time
        assert len(list(rendezvous.iterdir())) == 2
        children = tracking.child_runs(search._client, search.parent_run_id_)
        assert len(children) == 2
        # a timed-out barrier fails its trial: both must have completed
        assert {c.data.tags["hpo.outcome"] for c in children} == {"completed"}
        node_ids = {c.data.tags["hpo.node_id"] for c in children}
        assert "unknown" not in node_ids
        assert len(node_ids) == 2  # one trial per node
        ips = {c.data.tags["hpo.node_ip"] for c in children}
        assert len(ips) == 1  # simulated nodes share an IP: IP is not identity
    finally:
        ray.shutdown()
        simulated.shutdown()


# --- GPU feasibility (add-gpu-trial-support, design D2) -----------------------------


def _gpu_node(cpu, gpu=None):
    resources = {"CPU": cpu, "memory": 64 * 10**9}
    if gpu is not None:
        resources["GPU"] = gpu
    return {"Alive": True, "Resources": resources}


def test_check_feasible_gpu_requested_without_any_gpu(monkeypatch):
    monkeypatch.setattr(ray, "nodes", lambda: [_gpu_node(8), _gpu_node(4)])
    with pytest.raises(ValueError) as exc:
        cluster.check_feasible({"cpu": 1, "gpu": 1})
    assert "1 GPU(s)" in str(exc.value)
    assert "most GPUs is 0;" in str(exc.value)


def test_check_feasible_gpus_and_cpus_on_different_nodes(monkeypatch):
    monkeypatch.setattr(ray, "nodes", lambda: [_gpu_node(16), _gpu_node(4, 2)])
    with pytest.raises(ValueError) as exc:
        cluster.check_feasible({"cpu": 8, "gpu": 1})
    assert "no alive node has them all" in str(exc.value)
    assert "most CPUs on any node is 16," in str(exc.value)
    assert "most GPUs is 2;" in str(exc.value)
    with pytest.raises(ValueError, match="most GPUs is 2;"):
        cluster.check_feasible({"cpu": 1, "gpu": 10**1000})
    cluster.check_feasible({"cpu": 4, "gpu": 2})
    cluster.check_feasible({"cpu": 4, "gpu": 0.4})


def test_check_feasible_cpu_only_message_is_unchanged(monkeypatch):
    monkeypatch.setattr(ray, "nodes", lambda: [_gpu_node(8, 2)])
    with pytest.raises(ValueError) as exc:
        cluster.check_feasible({"cpu": 16, "gpu": 0})
    assert str(exc.value) == (
        "resources_per_trial requests 16 CPU(s) and 0 bytes of memory per "
        "trial, but no alive node has both: the most CPUs on any node is 8 "
        "and the most memory is 64000000000 bytes; lower the request or add "
        "a node that can fit one trial"
    )
