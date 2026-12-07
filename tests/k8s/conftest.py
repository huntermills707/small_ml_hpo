"""Fixtures for the k8s suite: the local kind environment, opt-in only.

Every test in this directory is marked ``k8s`` and skipped — not failed —
when the environment is unreachable (no ``kind-hpo`` kubectl context, or
the MLflow loopback port from ``deploy/profiles/kind.host.env`` does not
answer). With ``K8S_REQUIRE_ENVIRONMENT=1`` (set by the CI workflow) an
unreachable environment fails the tests instead, so a broken environment
cannot pass as an all-skipped run. Each test gets a unique walkthrough namespace, and the suite
deletes the namespace's experiments and registered models afterwards.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOST_PROFILE = ROOT / "deploy" / "profiles" / "kind.host.env"
KUBE_CONTEXT = "kind-hpo"


def load_host_profile() -> dict[str, str]:
    values = {}
    for line in HOST_PROFILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            values[key] = value
    return values


def _environment_reason() -> str | None:
    """None when the environment is reachable, else why it is not."""
    if not HOST_PROFILE.exists():
        return f"host profile {HOST_PROFILE} not found"
    try:
        contexts = subprocess.run(
            ["kubectl", "config", "get-contexts", "-o", "name"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"kubectl is unavailable: {exc}"
    if KUBE_CONTEXT not in contexts.stdout.split():
        return f"no kubectl context '{KUBE_CONTEXT}' (run deploy/kind/up.sh)"
    uri = urllib.parse.urlsplit(load_host_profile()["MLFLOW_TRACKING_URI"])
    try:
        # An HTTP check, not a bare TCP connect: the kind port mapping
        # accepts connections even when nothing healthy is behind it.
        with urllib.request.urlopen(
            f"{uri.scheme}://{uri.hostname}:{uri.port}/health", timeout=5
        ) as response:
            if response.status != 200:
                return f"MLflow health returned {response.status}"
    except OSError:
        return (f"MLflow at {uri.hostname}:{uri.port} is unreachable "
                "(run deploy/kind/up.sh)")
    return None


def pytest_collection_modifyitems(items):
    for item in items:
        if Path(str(item.fspath)).parent == Path(__file__).parent:
            item.add_marker(pytest.mark.k8s)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    setattr(item, "rep_" + report.when, report)


def keep_on_failure(request) -> bool:
    """K8S_KEEP_ON_FAILURE=1 keeps a failed test's experiments, models,
    ConfigMaps and RayJobs (with their clusters) for log inspection."""
    if not os.environ.get("K8S_KEEP_ON_FAILURE"):
        return False
    report = getattr(request.node, "rep_call", None)
    return report is not None and report.failed


@pytest.fixture(autouse=True)
def _require_environment(monkeypatch):
    reason = _environment_reason()
    if reason is not None:
        if os.environ.get("K8S_REQUIRE_ENVIRONMENT") == "1":
            pytest.fail(f"k8s environment required but unavailable: "
                        f"{reason}")
        pytest.skip(reason)
    for key, value in load_host_profile().items():
        monkeypatch.setenv(key, value)


@pytest.fixture()
def walkthrough_namespace(request):
    """A unique walkthrough namespace; its data is deleted afterwards."""
    namespace = "t" + uuid.uuid4().hex[:10]
    yield namespace
    if keep_on_failure(request):
        print(f"\nkeeping namespace {namespace} "
              "(experiments, models, runs)")
        return
    from mlflow.tracking import MlflowClient

    client = MlflowClient(
        tracking_uri=load_host_profile()["MLFLOW_TRACKING_URI"]
    )
    experiment = client.get_experiment_by_name(f"bike_sharing_{namespace}")
    if experiment is not None:
        client.delete_experiment(experiment.experiment_id)
    try:
        client.delete_registered_model(f"bike_sharing_champion_{namespace}")
    except Exception:
        pass


@pytest.fixture(scope="session")
def submit_module():
    """deploy/kind/submit.py, importable without packaging deploy/."""
    spec = importlib.util.spec_from_file_location(
        "hpo_kind_submit", ROOT / "deploy" / "kind" / "submit.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def mlflow_client():
    from mlflow.tracking import MlflowClient

    return MlflowClient(
        tracking_uri=load_host_profile()["MLFLOW_TRACKING_URI"]
    )


@pytest.fixture()
def tracked_rayjobs(request):
    """RayJob names to delete (with their clusters) after the test.

    A finished RayJob keeps its RayCluster for ttlSecondsAfterFinished so
    tests can read status and logs; deleting the RayJob frees the CPUs for
    the next test instead of waiting out the TTL.
    """
    names: list[str] = []
    yield names
    if keep_on_failure(request):
        if names:
            print(f"\nkeeping RayJobs: {', '.join(names)}")
        return
    for name in names:
        subprocess.run(
            ["kubectl", "--context", KUBE_CONTEXT, "-n", "hpo", "delete",
             "rayjob", name,
             "--ignore-not-found", "--wait=false"],
            capture_output=True, text=True,
        )


def kubectl_json(*args: str) -> dict:
    result = subprocess.run(
        ["kubectl", "--context", KUBE_CONTEXT, *args, "-o", "json"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {result.stderr}")
    return json.loads(result.stdout)
