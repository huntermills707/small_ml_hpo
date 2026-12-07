"""Entrypoint for the concurrent-promotion test: two RayJobs, one model.

Two of these run as separate RayJobs (separate Ray clusters, separate local
filesystems) in one walkthrough namespace. Each fits a tiny fresh session —
both share the new experiment through the creation-race tolerance — then
tags its parent run ``race.ready`` and waits (with a timeout) until both
parent runs carry the tag. Each then calls ``promote`` with its client's
champion-alias reads wrapped in a test-only handshake that fixes the order
deterministically:

1. after its initial champion read, each job tags ``race.read`` and waits
   until both jobs carry it — both have observed the same (absent) champion;
2. the job started with ``--lose`` delays its re-check until the champion
   alias exists, i.e. until the other job finished promoting.

So the winner re-checks an unchanged alias and moves it, and the loser's
re-check sees the moved alias and fails with ``ConcurrentPromotionError``
(exit code 3).
"""

from __future__ import annotations

import argparse
import sys
import time

READY_TAG = "race.ready"
READ_TAG = "race.read"


def _wait_for_tag(client, experiment_id: str, tag: str, timeout: float,
                  what: str) -> None:
    """Block until two parent runs of the experiment carry ``tag``."""
    deadline = time.monotonic() + timeout
    while True:
        tagged = client.search_runs(
            [experiment_id], filter_string=f"tags.`{tag}` = 'true'",
        )
        if len(tagged) >= 2:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"only {len(tagged)} session(s) {what} after {timeout:.0f}s; "
                "the race cannot be staged"
            )
        time.sleep(0.5)


class _HandshakeClient:
    """Wraps the session's MLflow client; intercepts champion-alias reads.

    ``promote`` reads the alias twice: once at its start (the observed
    champion) and once as the re-check before moving it. Every other call
    passes through unchanged.
    """

    def __init__(self, inner, *, run_id: str, experiment_id: str,
                 model: str, lose: bool, timeout: float) -> None:
        self._inner = inner
        self._run_id = run_id
        self._experiment_id = experiment_id
        self._model = model
        self._lose = lose
        self._timeout = timeout
        self._reads = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _alias_exists(self, alias: str) -> bool:
        from mlflow.exceptions import MlflowException

        try:
            self._inner.get_model_version_by_alias(self._model, alias)
            return True
        except MlflowException:
            return False

    def get_model_version_by_alias(self, name, alias):
        self._reads += 1
        if self._reads == 2 and self._lose:
            # The re-check: wait until the winner has moved the alias.
            deadline = time.monotonic() + self._timeout
            while not self._alias_exists(alias):
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"the other job did not promote {name} within "
                        f"{self._timeout:.0f}s; the race cannot be staged"
                    )
                time.sleep(0.2)
        try:
            return self._inner.get_model_version_by_alias(name, alias)
        finally:
            if self._reads == 1:
                # The initial read is done (even when it raised for a
                # missing alias): wait until the other job's is, too.
                self._inner.set_tag(self._run_id, READ_TAG, "true")
                _wait_for_tag(self._inner, self._experiment_id, READ_TAG,
                              self._timeout, "read the champion")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lose", action="store_true",
                        help="delay this job's champion re-check until the "
                             "other job has moved the alias, so this "
                             "promotion must lose the race")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)

    import os
    from pathlib import Path

    # The demo package sits at the repository root: /app in the image
    # (absolute(), not resolve(): a ConfigMap-mounted copy is a symlink
    # into ..data/, which resolve() would follow), parents[2] on the host.
    for candidate in (Path("/app"), Path(__file__).absolute().parents[2]):
        if (candidate / "demo").is_dir():
            sys.path.insert(0, str(candidate))
            break

    from demo import demo_config
    from hpo_template.promotion import ConcurrentPromotionError

    experiment, model = demo_config.namespaced_names(args.namespace)
    search, data = demo_config.make_search(
        6, os.environ["MLFLOW_TRACKING_URI"],
        mode="fresh", n_trials=2, n_startup_trials=1, seed=args.seed,
        step_budget=20, experiment=experiment, model=model,
    )
    search.fit(data.X_fit, data.y_fit)

    client = search._client
    experiment_id = client.get_experiment_by_name(experiment).experiment_id
    client.set_tag(search.parent_run_id_, READY_TAG, "true")
    _wait_for_tag(client, experiment_id, READY_TAG, args.timeout, "ready")

    search._client = _HandshakeClient(
        client, run_id=search.parent_run_id_, experiment_id=experiment_id,
        model=model, lose=args.lose, timeout=args.timeout,
    )
    try:
        outcome = search.promote(data.X_test, data.y_test)
    except ConcurrentPromotionError as exc:
        print(f"promotion conflicted as expected: {exc}")
        return 3
    print(f"promoted: {outcome.decision}, version {outcome.champion_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
