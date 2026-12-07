"""The four-session walkthrough: fresh, warm, greedy, warm.

Runs four sessions in order against one tracking store and registry, each
seeded from the parent sessions created earlier in the same run:

1. a fresh session on snapshot 6
2. a warm session on snapshot 7, seeded from session 1
3. a greedy session on snapshot 8, seeded from session 2
4. a warm session on snapshot 9, seeded from sessions 2 and 3 with gamma 0.8

Each session is fitted, promoted on its test month, and summarized.
CPU-only; small budgets keep the whole walkthrough to a few minutes.

Targets come from the environment: ``MLFLOW_TRACKING_URI`` (tracking store;
a fresh local SQLite store when unset), ``RAY_STORAGE`` (trial results) and
``RAY_ADDRESS`` (cluster). Against an external tracking store nothing is
deleted: each walkthrough run uses its own ``--namespace``, which names its
experiment and registered model, and ``--session N`` runs one session,
finding its parents in the tracking store.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

# Without RAY_ADDRESS the demo starts a local Ray with this interpreter.
# Ray's `uv run` integration (on by default under `uv run`) would still run
# its workers through `uv run` in a copy of the working directory, building
# a fresh ~1 GB .venv under /tmp/ray per Ray session that is never cleaned
# up. Ray reads the flag when it is imported, so it is set before anything
# imports ray (hpo_template does); an explicit setting wins. Against a
# cluster (RAY_ADDRESS set) the integration is left alone.
if not os.environ.get("RAY_ADDRESS"):
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

DEMO_DIR = Path(__file__).resolve().parent


def display_uri(uri: str) -> str:
    """The URI with any password masked, for printing."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(uri)
    if parts.password is None:
        return uri
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal: keep the brackets of the authority
        host = f"[{host}]"
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    return urlunsplit(parts._replace(netloc=f"{parts.username}:***@{host}"))
RUNS_DIR = DEMO_DIR.parent / "demo_runs"

NAMESPACE_TAG = "demo.namespace"
SESSION_TAG = "demo.session"

DEFAULT_FRESH_TRIALS = 12
DEFAULT_WARM_TRIALS = 10

# (session number, snapshot, mode, parent session numbers, extra kwargs)
PLAN = [
    (1, 6, "fresh", (), {"n_startup_trials": 4, "seed": 1}),
    (2, 7, "warm", (1,), {"n_startup_trials": 2, "seed": 2}),
    (3, 8, "greedy", (2,), {"seed": 3}),
    (4, 9, "warm", (2, 3), {"n_startup_trials": 2, "gamma": 0.8, "seed": 4}),
]

NAMESPACE_RE = re.compile(r"[A-Za-z0-9_.-]+")


def validate_namespace(namespace: str) -> str:
    """Reject namespaces that are not valid in experiment and model names."""
    if not NAMESPACE_RE.fullmatch(namespace):
        raise ValueError(
            f"invalid namespace {namespace!r}: only letters, digits, '_', "
            "'.' and '-' are allowed"
        )
    return namespace


def generate_namespace() -> str:
    return time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(2)


def run_session(k: int, tracking_uri: str, *, data_home=None,
                namespace: str | None = None, session: int | None = None,
                **kwargs):
    """One demo session: fit, tag, promote on the test month, summarize."""
    from demo import demo_config

    search, data = demo_config.make_search(
        k, tracking_uri, data_home=data_home, **kwargs
    )
    search.fit(data.X_fit, data.y_fit)
    if namespace is not None and session is not None:
        search._client.set_tag(search.parent_run_id_, NAMESPACE_TAG, namespace)
        search._client.set_tag(search.parent_run_id_, SESSION_TAG, str(session))
    search.promote(data.X_test, data.y_test)
    print(f"=== session on snapshot {k} ({search.mode} mode) ===")
    search.summary()
    print()
    return search


def run_plan_session(number: int, tracking_uri: str, *, parents=(),
                     namespace: str | None = None, data_home=None,
                     fresh_trials: int = DEFAULT_FRESH_TRIALS,
                     warm_trials: int = DEFAULT_WARM_TRIALS,
                     n_seeds: int = 3, step_budget: int | None = None,
                     max_concurrent_trials: int | None = None,
                     cpus_per_trial: int | None = None):
    """One walkthrough session from the plan; the caller resolves parents."""
    from demo import demo_config

    for n, k, mode, _, extra in PLAN:
        if n == number:
            break
    else:
        raise ValueError(
            f"unknown session {number}; the walkthrough has sessions 1-4"
        )
    kwargs = dict(extra)
    kwargs["mode"] = mode
    if mode != "greedy":
        budget = fresh_trials if mode == "fresh" else warm_trials
        kwargs["n_trials"] = budget
        # Keep small budgets runnable: never demand more startup/seed
        # trials than the budget allows.
        if mode == "fresh":
            kwargs["n_startup_trials"] = min(kwargs["n_startup_trials"],
                                             budget)
        else:
            kwargs["n_seeds"] = min(n_seeds, budget)
            kwargs["n_startup_trials"] = min(
                kwargs["n_startup_trials"],
                max(0, budget - kwargs["n_seeds"]),
            )
    if mode != "fresh":
        kwargs["parents"] = list(parents)
        kwargs.setdefault("n_seeds", n_seeds)
    if step_budget is not None:
        kwargs["step_budget"] = step_budget
    if max_concurrent_trials is not None:
        kwargs["max_concurrent_trials"] = max_concurrent_trials
    if cpus_per_trial is not None:
        kwargs["cpus_per_trial"] = cpus_per_trial
    if namespace is not None:
        experiment, model = demo_config.namespaced_names(namespace)
        kwargs["experiment"] = experiment
        kwargs["model"] = model
    return run_session(k, tracking_uri, data_home=data_home,
                       namespace=namespace, session=number, **kwargs)


def run_walkthrough(
    tracking_uri: str,
    data_home=None,
    *,
    fresh_trials: int = DEFAULT_FRESH_TRIALS,
    warm_trials: int = DEFAULT_WARM_TRIALS,
    n_seeds: int = 3,
    step_budget: int | None = None,
    n_trials: int | None = None,
    namespace: str | None = None,
    max_concurrent_trials: int | None = None,
    cpus_per_trial: int | None = None,
) -> list:
    """The four-session walkthrough, in order, chained by parent run IDs."""
    if n_trials is not None:
        fresh_trials = warm_trials = n_trials
    common = dict(
        data_home=data_home, namespace=namespace, n_seeds=n_seeds,
        step_budget=step_budget, fresh_trials=fresh_trials,
        warm_trials=warm_trials, max_concurrent_trials=max_concurrent_trials,
        cpus_per_trial=cpus_per_trial,
    )
    s1 = run_plan_session(1, tracking_uri, **common)
    s2 = run_plan_session(2, tracking_uri,
                          parents=[s1.parent_run_id_], **common)
    s3 = run_plan_session(3, tracking_uri,
                          parents=[s2.parent_run_id_], **common)
    s4 = run_plan_session(4, tracking_uri,
                          parents=[s2.parent_run_id_, s3.parent_run_id_],
                          **common)
    return [s1, s2, s3, s4]


def find_parent_run_ids(client, experiment: str, namespace: str,
                        session_numbers) -> list[str]:
    """Each parent session number resolves to exactly one FINISHED run."""
    from hpo_template import tracking

    experiment_obj = client.get_experiment_by_name(experiment)
    parents = []
    for number in session_numbers:
        runs = []
        if experiment_obj is not None:
            runs = client.search_runs(
                [experiment_obj.experiment_id],
                filter_string=(
                    f"tags.`{tracking.PARENT_ROLE_TAG}` = "
                    f"'{tracking.PARENT_ROLE_VALUE}' and "
                    f"tags.`{NAMESPACE_TAG}` = '{namespace}' and "
                    f"tags.`{SESSION_TAG}` = '{number}'"
                ),
            )
        finished = [r for r in runs if r.info.status == "FINISHED"]
        if not finished:
            raise ValueError(
                f"session {number} of namespace '{namespace}' is missing: "
                "run it first (no finished session found in the tracking "
                "store)"
            )
        if len(finished) > 1:
            raise ValueError(
                f"session {number} of namespace '{namespace}' is "
                f"duplicated: {len(finished)} finished sessions found; "
                "use a fresh namespace"
            )
        parents.append(finished[0].info.run_id)
    return parents


def run_single_session(number: int, tracking_uri: str, namespace: str,
                       *, data_home=None, n_trials: int | None = None,
                       **kwargs):
    """One session of a namespaced walkthrough, parents from the store."""
    from demo import demo_config
    from hpo_template import tracking

    plan_numbers = {n for n, *_ in PLAN}
    if number not in plan_numbers:
        raise ValueError(
            f"unknown session {number}; the walkthrough has sessions 1-4"
        )
    if n_trials is not None:
        kwargs["fresh_trials"] = kwargs["warm_trials"] = n_trials
    client = tracking.make_client(tracking_uri)
    experiment, _ = demo_config.namespaced_names(namespace)
    parent_numbers = next(
        p for n, _, _, p, _ in PLAN if n == number
    )
    parents = find_parent_run_ids(client, experiment, namespace,
                                  parent_numbers)
    return run_plan_session(number, tracking_uri, parents=parents,
                            namespace=namespace, data_home=data_home,
                            **kwargs)


def main(argv=None) -> int:
    sys.path.insert(0, str(DEMO_DIR.parent))

    parser = argparse.ArgumentParser(
        description="Bike Sharing walkthrough: fresh -> warm -> greedy -> warm",
    )
    parser.add_argument("--n-trials", type=int, default=None,
                        help="trial budget per searching session")
    parser.add_argument("--max-concurrent-trials", type=int, default=None,
                        help="how many trials run at once")
    parser.add_argument("--cpus-per-trial", type=int, default=None,
                        help="CPUs each trial reserves")
    parser.add_argument("--step-budget", type=int, default=None,
                        help="ASHA step budget (max boosting rounds)")
    parser.add_argument("--namespace", default=None,
                        help="names the run's experiment and model; "
                             "generated when omitted")
    parser.add_argument("--session", type=int, default=None,
                        help="run only this session (1-4), finding its "
                             "parents in the tracking store")
    args = parser.parse_args(argv)

    try:
        # `is not None`: an explicitly empty --namespace is invalid, not
        # a request for a generated one.
        namespace = (validate_namespace(args.namespace)
                     if args.namespace is not None else generate_namespace())
    except ValueError as exc:
        parser.error(str(exc))

    trial_kwargs = {}
    if args.n_trials is not None:
        trial_kwargs["n_trials"] = args.n_trials
    if args.max_concurrent_trials is not None:
        trial_kwargs["max_concurrent_trials"] = args.max_concurrent_trials
    if args.cpus_per_trial is not None:
        trial_kwargs["cpus_per_trial"] = args.cpus_per_trial
    if args.step_budget is not None:
        trial_kwargs["step_budget"] = args.step_budget

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    external = bool(tracking_uri)
    if not external:
        # A fresh local store per walkthrough; single-session invocations
        # keep it, so sessions 1-4 can run as separate local commands.
        if args.session is None and RUNS_DIR.exists():
            shutil.rmtree(RUNS_DIR)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        tracking_uri = f"sqlite:///{RUNS_DIR / 'mlflow.db'}"

    print("Bike Sharing demo: monthly snapshots, "
          "fresh -> warm -> greedy -> warm")
    print(f"Tracking store: {display_uri(tracking_uri)}"
          + (" (from MLFLOW_TRACKING_URI; existing data is kept)"
             if external else ""))
    print(f"Namespace: {namespace}\n")

    if args.session is not None:
        run_single_session(args.session, tracking_uri, namespace,
                           **trial_kwargs)
    else:
        run_walkthrough(tracking_uri, namespace=namespace, **trial_kwargs)

    shown = display_uri(tracking_uri)
    print(f"Tracking store: {shown}")
    if tracking_uri.startswith(("http://", "https://")):
        # A running tracking server serves its own UI.
        print("Inspect at:", shown)
    else:
        print("Inspect with: uv run mlflow ui --backend-store-uri", shown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
