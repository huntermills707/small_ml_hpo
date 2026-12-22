"""GPU trials on Kubernetes: needs the environment from ``up.sh --gpu``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hpo_template import tracking
from tests.k8s.conftest import keep_on_failure, kubectl_json

GPU_JOB = Path(__file__).resolve().parent / "gpu_job.py"
CASES = {"xgboost": "xgboost", "skorch": "skorch", "fractional": "xgboost"}


@pytest.fixture()
def two_gpus():
    """Skip without two schedulable GPUs; fail when K8S_REQUIRE_GPU=1."""
    gpus = sum(int(node["status"]["allocatable"].get("nvidia.com/gpu", 0))
               for node in kubectl_json("get", "nodes")["items"])
    if gpus < 2:
        reason = (f"needs 2 schedulable GPUs, the cluster has {gpus} "
                  "(deploy/kind/up.sh --gpu)")
        if os.environ.get("K8S_REQUIRE_GPU") == "1":
            pytest.fail(reason)
        pytest.skip(reason)


@pytest.fixture()
def gpu_run(two_gpus, submit_module, mlflow_client, walkthrough_namespace,
            tracked_rayjobs, request):
    """The finished GPU job's namespace; its data is deleted afterwards."""
    ns = walkthrough_namespace
    configmap = f"gpu-job-{ns}"
    manifest = submit_module.kubectl(
        "-n", "hpo", "create", "configmap", configmap,
        f"--from-file=gpu_job.py={GPU_JOB}", "--dry-run=client", "-o", "yaml")
    submit_module.kubectl("apply", "-f", "-", input_text=manifest)
    name = f"hpo-{ns}-gpu"
    tracked_rayjobs.append(name)
    submit_module.apply(
        name, f"python /app/tests/k8s/gpu_job.py --namespace {ns}",
        head_configmap=configmap, gpus_per_worker=1)
    yield name, ns
    if keep_on_failure(request):
        print(f"\nkeeping ConfigMap {configmap} and experiments {ns}_*")
        return
    submit_module.kubectl("-n", "hpo", "delete", "configmap", configmap,
                          "--ignore-not-found", "--wait=false")
    for case in CASES:
        experiment = mlflow_client.get_experiment_by_name(f"{ns}_{case}")
        if experiment is not None:
            mlflow_client.delete_experiment(experiment.experiment_id)


def test_gpu_trials_run_on_gpu_workers(gpu_run, submit_module, mlflow_client):
    name, ns = gpu_run
    result = submit_module.wait(name, timeout=1500)
    assert result["jobStatus"] == "SUCCEEDED", result

    for case, library in CASES.items():
        experiment = mlflow_client.get_experiment_by_name(f"{ns}_{case}")
        runs = mlflow_client.search_runs([experiment.experiment_id])
        children = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
        [parent] = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
        assert len(children) == 4, case
        # every trial trained on CUDA, as read back from the trained model
        for run in children:
            assert json.loads(run.data.tags[tracking.DEVICES_TAG]) == {
                library: "cuda"}, case
            assert tracking.DEVICE_WARNING_TAG not in run.data.tags, case
        # on both GPU workers, never on the head
        assert len({r.data.tags["hpo.node_id"] for r in children}) == 2, case
        # the head has no GPU, so the refit ran on its CPU
        assert parent.data.params["refit_device"] == "cpu", case
