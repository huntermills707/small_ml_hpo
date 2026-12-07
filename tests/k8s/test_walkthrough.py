"""The walkthrough as four RayJobs, one per session (task 6.1)."""

from __future__ import annotations

import json
import os


def parent_runs(client, namespace):
    from hpo_template import tracking

    experiment = client.get_experiment_by_name(f"bike_sharing_{namespace}")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    return {
        r.data.tags["demo.session"]: r
        for r in runs
        if r.data.tags.get(tracking.PARENT_ROLE_TAG)
        == tracking.PARENT_ROLE_VALUE
    }


def test_walkthrough_as_four_rayjobs(walkthrough_namespace, submit_module,
                                     mlflow_client, tracked_rayjobs):
    ns = walkthrough_namespace
    cluster_names = []
    for session in (1, 2, 3, 4):
        name = f"hpo-{ns}-s{session}"
        tracked_rayjobs.append(name)
        result = submit_module.submit(
            name,
            submit_module.build_entrypoint(
                session, ns, n_trials=4, step_budget=20,
            ),
            timeout=1800,
        )
        assert result["jobStatus"] == "SUCCEEDED", result
        cluster_names.append(result["rayClusterName"])
        # Deleting the RayJob deletes its (finished) RayCluster now instead
        # of after the TTL, freeing the CPUs for the next session. With
        # K8S_KEEP_ON_FAILURE the jobs are kept until teardown instead, so
        # a failure in the assertions below still leaves them to inspect.
        if not os.environ.get("K8S_KEEP_ON_FAILURE"):
            submit_module.kubectl("-n", "hpo", "delete", "rayjob", name,
                                  "--wait=false")

    # every job ran on its own Ray cluster
    assert len(set(cluster_names)) == 4
    assert all(cluster_names)

    parents = parent_runs(mlflow_client, ns)
    assert set(parents) == {"1", "2", "3", "4"}
    modes = {n: r.data.params["mode"] for n, r in parents.items()}
    assert modes == {"1": "fresh", "2": "warm", "3": "greedy", "4": "warm"}
    # sessions 2-4 link the right parents, resolved from the shared store
    assert json.loads(parents["2"].data.tags["parent_ids"]) == \
        [parents["1"].info.run_id]
    assert json.loads(parents["3"].data.tags["parent_ids"]) == \
        [parents["2"].info.run_id]
    assert json.loads(parents["4"].data.tags["parent_ids"]) == \
        [parents["2"].info.run_id, parents["3"].info.run_id]
    # all four record promotion decisions
    for run in parents.values():
        assert "promotion_decision" in run.data.params
