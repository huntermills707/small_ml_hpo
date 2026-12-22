"""Distributed execution checks: workers, object store, server (task 6.2)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest

from tests.k8s.conftest import keep_on_failure, kubectl_json, load_host_profile

SPREAD_JOB = Path(__file__).resolve().parent / "spread_job.py"


@pytest.fixture()
def spread_configmap(walkthrough_namespace, submit_module, request):
    """spread_job.py as a ConfigMap mounted into the head pod."""
    name = f"spread-job-{walkthrough_namespace}"
    manifest = submit_module.kubectl(
        "-n", "hpo", "create", "configmap", name,
        f"--from-file=spread_job.py={SPREAD_JOB}",
        "--dry-run=client", "-o", "yaml",
    )
    submit_module.kubectl("apply", "-f", "-", input_text=manifest)
    yield name
    if keep_on_failure(request):
        print(f"\nkeeping ConfigMap {name}")
        return
    submit_module.kubectl("-n", "hpo", "delete", "configmap", name,
                          "--ignore-not-found", "--wait=false")


def _pod_image_ids(cluster_name: str) -> dict[str, set[str]]:
    """imageID per Ray role, for the pods of one Ray cluster."""
    pods = kubectl_json(
        "-n", "hpo", "get", "pods",
        "-l", f"ray.io/cluster={cluster_name}",
    )
    ids: dict[str, set[str]] = {"head": set(), "worker": set()}
    for pod in pods["items"]:
        role = ("head" if "head" in pod["metadata"]["name"] else "worker")
        for status in pod["status"].get("containerStatuses", []):
            if status.get("imageID"):
                ids[role].add(status["imageID"])
    return ids


def _result_keys() -> set[str]:
    """Every object key under the host profile's RAY_STORAGE prefix."""
    import boto3

    profile = load_host_profile()
    s3 = boto3.client("s3", endpoint_url=profile["AWS_ENDPOINT_URL"])
    bucket, _, prefix = profile["RAY_STORAGE"].removeprefix("s3://") \
        .partition("/")
    keys: set[str] = set()
    for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix):
        keys.update(o["Key"] for o in page.get("Contents", []))
    return keys


def test_session_runs_distributed(walkthrough_namespace, submit_module,
                                  mlflow_client, tracked_rayjobs,
                                  spread_configmap):
    ns = walkthrough_namespace
    name = f"hpo-{ns}-s1"
    tracked_rayjobs.append(name)
    # RAY_STORAGE is shared across sessions: only keys that appear after
    # this snapshot count as this session's trial results.
    keys_before = _result_keys()
    # Trials start only once both workers joined (spread_job.py); with
    # 2-CPU trials, 2-CPU workers and a 0-CPU head, the two concurrent
    # trials then cannot share a node, so the two-node assertion below
    # does not depend on scheduling luck.
    entrypoint = submit_module.build_entrypoint(
        1, ns, n_trials=4, max_concurrent_trials=2,
        cpus_per_trial=2, step_budget=20,
    ).replace("python /app/demo/run_demo.py",
              "python /app/tests/k8s/spread_job.py --workers 2", 1)
    submit_module.apply(name, entrypoint, head_configmap=spread_configmap)

    # While the job runs, capture the image digests of head and workers.
    cluster_name = None
    image_ids = None
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        status = kubectl_json("-n", "hpo", "get", "rayjob", name) \
            .get("status", {})
        cluster_name = status.get("rayClusterName") or cluster_name
        if cluster_name:
            ids = _pod_image_ids(cluster_name)
            if ids["head"] and ids["worker"]:
                image_ids = ids
                break
        time.sleep(5)
    assert image_ids is not None, "no head and worker pods observed"

    result = submit_module.wait(name, timeout=1800)
    assert result["jobStatus"] == "SUCCEEDED", result
    # tracked_rayjobs deletes the RayJob (and its finished cluster) right
    # after the test, or keeps it for inspection with K8S_KEEP_ON_FAILURE.

    # head and workers ran the same image digest
    assert len(image_ids["head"]) == 1
    assert len(image_ids["worker"]) == 1
    assert image_ids["head"] == image_ids["worker"]

    from tests.k8s.test_walkthrough import parent_runs

    parent = parent_runs(mlflow_client, ns)["1"]
    parent_id = parent.info.run_id

    # trials ran on two distinct worker nodes
    children = mlflow_client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.`mlflow.parentRunId` = '{parent_id}'",
    )
    node_ids = {
        r.data.tags.get("hpo.node_id") for r in children
    } - {None, "unknown"}
    assert len(node_ids) == 2

    # no shared-storage warning on the parent run (the tag also carries
    # others: this session's step budget is below the declared length)
    assert "local storage" not in parent.data.tags.get("hpo.warning", "")

    # every trial of this session synced its trial directory to the object
    # store (listed from the host): a child run is named str(trial), which
    # Tune's trial directory name starts with, and Tune's loggers write a
    # params.json into each trial directory.
    new_keys = _result_keys() - keys_before
    synced_trial_dirs = {
        key.split("/")[-2] for key in new_keys
        if key.endswith("/params.json")
    }
    missing = [
        r.info.run_name for r in children
        if not any(d.startswith(r.info.run_name) for d in synced_trial_dirs)
    ]
    assert children and not missing, (
        f"trials without a synced trial directory under "
        f"{load_host_profile()['RAY_STORAGE']}: {missing}; "
        f"new params.json directories: {sorted(synced_trial_dirs)}"
    )

    # the trials table is retrievable through the MLflow server
    with tempfile.TemporaryDirectory() as tmp:
        mlflow_client.download_artifacts(parent_id, "trials.jsonl", tmp)
        assert (Path(tmp) / "trials.jsonl").stat().st_size > 0
