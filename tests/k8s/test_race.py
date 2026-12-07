"""Two jobs promote one model at the same time (task 6.3).

Two RayJobs on separate Ray clusters (separate local filesystems) fit tiny
sessions in one new namespace, wait on a ``race.ready`` barrier and then
promote together. Exactly one promotion must win; the other fails with
``ConcurrentPromotionError`` and its registered version is marked
conflicted.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hpo_template import promotion

RACE_JOB = Path(__file__).resolve().parent / "race_job.py"

RACE_ENTRYPOINT = (
    "python /app/tests/k8s/race_job.py --namespace {ns} --seed {seed}"
    "{extra}"
)


@pytest.fixture()
def race_configmap(walkthrough_namespace, submit_module, request):
    """race_job.py as a ConfigMap mounted into the head pods, so editing
    the script needs no image rebuild."""
    name = f"race-job-{walkthrough_namespace}"
    manifest = submit_module.kubectl(
        "-n", "hpo", "create", "configmap", name,
        f"--from-file=race_job.py={RACE_JOB}",
        "--dry-run=client", "-o", "yaml",
    )
    submit_module.kubectl("apply", "-f", "-", input_text=manifest)
    yield name
    if _keep_resources(request):
        print(f"\nkeeping ConfigMap {name}")
        return
    submit_module.kubectl("-n", "hpo", "delete", "configmap", name,
                          "--ignore-not-found", "--wait=false")


def _keep_resources(request) -> bool:
    from tests.k8s.conftest import keep_on_failure

    return keep_on_failure(request)


def test_two_jobs_promote_one_model_at_once(walkthrough_namespace,
                                            submit_module, mlflow_client,
                                            tracked_rayjobs, race_configmap):
    ns = walkthrough_namespace
    results = {}
    errors = {}

    def run(seed: int, extra: str) -> None:
        name = f"hpo-{ns}-race{seed}"
        tracked_rayjobs.append(name)
        try:
            results[seed] = submit_module.submit(
                name,
                RACE_ENTRYPOINT.format(ns=ns, seed=seed, extra=extra),
                timeout=1800,
                head_configmap=race_configmap,
            )
        except Exception as exc:  # noqa: BLE001 - reported in assertions
            errors[seed] = exc

    # Both jobs read the (absent) champion before either moves it; the
    # second job re-checks only after the first moved the alias (see the
    # handshake in race_job.py), so the second must lose.
    threads = [threading.Thread(target=run, args=(11, "")),
               threading.Thread(target=run, args=(22, " --lose"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    statuses = {seed: r["jobStatus"] for seed, r in results.items()}
    assert sorted(statuses.values()) == ["FAILED", "SUCCEEDED"], statuses
    # separate Ray clusters, separate filesystems
    clusters = {r["rayClusterName"] for r in results.values()}
    assert len(clusters) == 2

    # the loser failed with the concurrent-promotion error, recorded on
    # its parent run
    from hpo_template import tracking

    experiment = mlflow_client.get_experiment_by_name(f"bike_sharing_{ns}")
    parents = [
        r for r in mlflow_client.search_runs([experiment.experiment_id])
        if r.data.tags.get(tracking.PARENT_ROLE_TAG)
        == tracking.PARENT_ROLE_VALUE
    ]
    assert len(parents) == 2
    conflicted = [r for r in parents
                  if promotion.CONFLICT_TAG in r.data.tags]
    assert len(conflicted) == 1
    error = conflicted[0].data.tags.get(tracking.PROMOTION_ERROR_TAG, "")
    assert "concurrent promotion" in error

    # the registry: the champion is the winner; the loser's version is
    # marked conflicted; the champion's baseline is its predecessor
    model = f"bike_sharing_champion_{ns}"
    versions = mlflow_client.search_model_versions(f"name='{model}'")
    assert len(versions) == 2
    alias = mlflow_client.get_model_version_by_alias(model, "champion")
    champion = mlflow_client.get_model_version(model, alias.version)
    other = next(v for v in versions if v.version != alias.version)
    assert champion.tags["decision"] in (
        promotion.DECISION_FIRST, promotion.DECISION_CHALLENGER,
        promotion.DECISION_RETAINED,
    )
    assert champion.tags["baseline_champion_version"] == "none"
    assert other.tags["decision"] == promotion.DECISION_CONFLICT
    assert other.tags[promotion.PROMOTION_STATUS_TAG] == "conflict"
