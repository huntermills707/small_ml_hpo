"""MLflow parent/child runs, trials table, reading parent sessions.

Design D7:
- one parent run per session, opened before tuning, FINISHED at the end of
  ``fit``; test scoring and promotion log to it afterwards, and their errors
  are recorded as tags without changing its completed status;
- child runs come from ``MLflowLoggerCallback`` with the
  ``mlflow.parentRunId`` tag (what the MLflow UI uses for nesting);
- the trials table is built on the driver from the TrialRecorder and logged
  as ``trials.jsonl`` on the parent run — one artifact download per named
  parent instead of searching child runs;
- seed selection reads parent sessions back from their trials tables;
- the CV is recorded as its splitter class plus a digest of the materialized
  folds, and the scorer as a best-effort canonical description whose function
  names are unambiguous (anonymous and locally defined functions carry a
  code-and-closure fingerprint). Neither is ever a reason to reject a
  session.

MLflow 3.18 notes: filesystem tracking stores require
``MLFLOW_ALLOW_FILE_STORE=true`` (handled in :func:`configure`); we use the
``MlflowClient`` API throughout, since parts of the fluent API were removed.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from hpo_template import storage
from hpo_template.seeds import SessionMeta, TrialRow, canonical_config
from hpo_template.space import parse_space_definition

TRIALS_TABLE_FILE = "trials.jsonl"
PARENT_ROLE_TAG = "hpo.role"
PARENT_ROLE_VALUE = "parent"

SCORE_ERROR_TAG = "hpo.score_error"
PROMOTION_ERROR_TAG = "hpo.promotion_error"
WARNING_TAG = "hpo.warning"
# The step adapter a step-wise session trained through (experiment-tracking
# spec); absent on sessions that do not train step by step.
STEP_ADAPTER_TAG = "hpo.step_adapter"
# Per-trial effective thread counts (JSON by library) and the over-reservation
# warning (trial-resources spec).
THREADS_TAG = "hpo.threads"
THREAD_WARNING_TAG = "hpo.thread_warning"

# Per-trial effective devices (JSON by library, or "unknown" for a trial that
# never reported) and the reserved-but-unused-GPU warning.
DEVICES_TAG = "hpo.devices"
DEVICE_WARNING_TAG = "hpo.device_warning"


def device_tags(devices: dict[str, str] | None,
                trial_gpus: float) -> dict[str, str]:
    """Child-run tags for one trial's effective devices (design D9).

    A trial that reserved a GPU, trained at least one library on CPU and
    none on a GPU gets a warning; it continues either way.
    """
    if devices is None:
        return {DEVICES_TAG: "unknown"}
    tags = {DEVICES_TAG: json.dumps(devices, sort_keys=True)}
    used = set(devices.values())
    if trial_gpus > 0 and "cpu" in used and "cuda" not in used:
        libraries = ", ".join(sorted(
            name for name, device in devices.items() if device == "cpu"))
        tags[DEVICE_WARNING_TAG] = (
            f"the trial reserved {trial_gpus:g} GPU(s) but trained on CPU "
            f"({libraries})"
        )
    return tags


def add_warning(client: Any, run_id: str, message: str) -> None:
    """Append a warning to the parent run's warning tag (once)."""
    existing = client.get_run(run_id).data.tags.get(WARNING_TAG)
    recorded = existing.split(" | ") if existing else []
    if message not in recorded:
        client.set_tag(run_id, WARNING_TAG, " | ".join([*recorded, message]))


def thread_tags(snapshot: dict[str, Any],
                trial_cpus: int | None) -> dict[str, str]:
    """Child-run tags for one trial's effective-thread snapshot.

    Records the counts under ``hpo.threads``; when any count exceeds the
    trial's CPU reservation, adds ``hpo.thread_warning`` naming the worst
    library, its thread count and the reservation. The trial continues
    either way.
    """
    tags = {THREADS_TAG: json.dumps(snapshot, sort_keys=True)}
    if trial_cpus is not None:
        over = {name: int(n) for name, n in snapshot.items()
                if int(n) > trial_cpus}
        if over:
            name, count = max(over.items(), key=lambda kv: kv[1])
            tags[THREAD_WARNING_TAG] = (
                f"{name} uses {count} threads, exceeding the "
                f"{trial_cpus}-CPU reservation"
            )
    return tags


@dataclass
class LoadedSession:
    """A parent session loaded for seed selection (design D10)."""

    meta: SessionMeta
    rows: list[TrialRow]
    space: dict  # name -> Optuna distribution
    space_fingerprint: str
    estimator_identity: str = "legacy-lightgbm"


def configure(tracking_uri: str) -> None:
    """Point MLflow at a tracking URI, allowing file stores on MLflow 3.x."""
    import mlflow

    if tracking_uri.startswith("file:") or "://" not in tracking_uri:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)


def make_client(tracking_uri: str):
    from mlflow.tracking import MlflowClient

    configure(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def ensure_experiment(client: Any, name: str,
                      artifact_location: str | None = None) -> str:
    """The experiment's ID, creating it if needed (design D5).

    An experiment's artifact location is fixed when it is created: an
    existing experiment must match a requested ``artifact_location`` (after
    normalizing local paths to absolute ``file:`` URIs), or the session is
    rejected before anything is recorded.

    Two sessions starting on the same new experiment at once both use the
    one that ends up created (design D9): a lost creation race is not an
    error, and the winner's artifact location is checked like any other
    existing experiment's.
    """
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        try:
            if artifact_location is not None:
                # A plain local path goes to MLflow as an absolute file:
                # URI: MLflow rejects locations that collide with its own
                # scheme prefixes (e.g. a POSIX directory named "runs:v1").
                return client.create_experiment(
                    name,
                    artifact_location=storage.normalize_location(
                        artifact_location),
                )
            return client.create_experiment(name)
        except MlflowException as exc:
            if str(getattr(exc, "error_code", "")) != \
                    "RESOURCE_ALREADY_EXISTS":
                raise
            # Another session created the experiment while this one was
            # starting; fall through to the artifact-location check.
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
    if artifact_location is not None:
        existing = experiment.artifact_location
        if storage.normalize_location(existing) != \
                storage.normalize_location(artifact_location):
            raise ValueError(
                f"experiment '{name}' already exists with artifact location "
                f"'{storage.redact(existing)}', which differs from "
                f"artifact_location '{storage.redact(artifact_location)}'; "
                "an experiment's location is fixed when it is created, so "
                "use a new experiment_name to store artifacts elsewhere"
            )
    return experiment.experiment_id


# --- scorer and CV descriptions (design D7) ------------------------------------

def _type_name(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}:{cls.__qualname__}"


def _function_fingerprint(fn: Any) -> str:
    """SHA-256 over a function's code, constants, defaults and closure."""
    h = hashlib.sha256()
    code = getattr(fn, "__code__", None)
    if code is not None:
        h.update(code.co_code)
        h.update(repr(code.co_consts).encode("utf-8"))
        h.update(repr(code.co_names).encode("utf-8"))
    h.update(repr(getattr(fn, "__defaults__", None)).encode("utf-8"))
    closure = getattr(fn, "__closure__", None) or ()
    for cell in closure:
        try:
            h.update(repr(cell.cell_contents).encode("utf-8"))
        except ValueError:  # empty cell
            h.update(b"<empty>")
    return h.hexdigest()


class _Describer:
    """Best-effort canonical encoder; never raises, tracks completeness."""

    def __init__(self) -> None:
        self.complete = True

    def encode(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {str(k): self.encode(v) for k, v in
                    sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [self.encode(v) for v in value]
        self.complete = False
        return {"unserializable": _type_name(value)}

    def describe_function(self, fn: Any) -> Any:
        if isinstance(fn, functools.partial):
            return {
                "kind": "partial",
                "function": self.describe_function(fn.func),
                "args": self.encode(list(fn.args)),
                "keywords": self.encode(dict(fn.keywords or {})),
            }
        if callable(fn) and not hasattr(fn, "__code__") and not isinstance(
            fn, (type(len), type(str.lower))  # builtins / method descriptors
        ):
            # a callable instance: its type plus its instance state
            state = getattr(fn, "__dict__", None)
            return {
                "kind": "callable_instance",
                "type": _type_name(fn),
                "state": self.encode(dict(state)) if state else None,
            }
        name = f"{getattr(fn, '__module__', '?')}:{getattr(fn, '__qualname__', repr(fn))}"
        description: dict[str, Any] = {"kind": "function", "name": name}
        qualname = getattr(fn, "__qualname__", "")
        if "<lambda>" in qualname or "<locals>" in qualname:
            # Anonymous or locally defined: the name is ambiguous, so add a
            # fingerprint of the code and captured values.
            description["code_fingerprint"] = _function_fingerprint(fn)
        return description


# MLflow's SQL store truncates params around 6000 characters; stay well
# under that so the recorded description is always valid JSON.
MAX_SCORER_DESCRIPTION_CHARS = 4000


def describe_scorer(scoring: Any) -> tuple[str, bool]:
    """Canonical JSON description of the scoring parameter.

    Returns (description, complete). Never raises: values the encoder cannot
    represent (including self-referencing structures and values that survive
    encoding but not JSON serialization) are marked unserializable, and
    oversized descriptions are replaced by a bounded digest summary; both
    mark the description incomplete (the parent run is then tagged
    ``scorer_description_complete=false``).
    """
    d = _Describer()
    try:
        if scoring is None:
            description = {"kind": "estimator_score"}
        elif isinstance(scoring, str):
            description = {"kind": "named", "name": scoring}
        elif hasattr(scoring, "_score_func"):  # a scikit-learn scorer object
            description = {
                "kind": "scorer",
                "score_func": d.describe_function(scoring._score_func),
                "sign": getattr(scoring, "_sign", 1),
                "response_method": sorted(
                    getattr(scoring, "_response_method", ()) or ()
                ),
                "kwargs": d.encode(dict(getattr(scoring, "_kwargs", {}) or {})),
            }
        elif callable(scoring):
            description = d.describe_function(scoring)
        else:
            description = {"kind": "unknown", "type": _type_name(scoring)}
            d.complete = False
        text = json.dumps(description, sort_keys=True, separators=(",", ":"))
    except Exception:
        # A description is provenance only; it must never abort a session.
        text = json.dumps({"kind": "unknown", "type": _type_name(scoring)})
        d.complete = False
    if len(text) > MAX_SCORER_DESCRIPTION_CHARS:
        text = json.dumps({
            "kind": "oversized",
            "type": _type_name(scoring),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }, sort_keys=True, separators=(",", ":"))
        d.complete = False
    return text, d.complete


def describe_cv(cv: Any) -> str:
    """The splitter's class (``module:qualname``), or ``iterable``."""
    if type(cv).__name__ == "_CVIterableWrapper":
        # check_cv wraps a plain iterable of index pairs in this private
        # class; record what the user passed, not sklearn's wrapper.
        return "iterable"
    if hasattr(cv, "split"):
        return _type_name(cv)
    return "iterable"


def folds_digest(folds: list) -> str:
    """SHA-256 over every fold's train and validation index arrays, in order."""
    h = hashlib.sha256()
    for train_idx, val_idx in folds:
        h.update(np.asarray(train_idx, dtype=np.int64).tobytes())
        h.update(np.asarray(val_idx, dtype=np.int64).tobytes())
    return h.hexdigest()


# --- parent run -----------------------------------------------------------------

@dataclass
class ParentRunInfo:
    """Everything recorded on the parent run when it is opened."""

    requested_mode: str
    n_seeds: int
    n_startup_trials: int
    n_trials: int
    gamma: float
    protocol: str  # the session's validation protocol: "holdout" or "cv"
    enable_pruning: bool
    # ASHA settings; None (never recorded) for cross-validation sessions.
    max_iter: int | None
    grace_period: int | None
    reduction_factor: int | None
    parent_ids: list[str]
    space_definition: str  # canonical JSON (serialize_distributions)
    space_fingerprint: str
    estimator_identity: str  # canonical JSON
    scorer_description: str  # canonical JSON
    scorer_complete: bool
    cv_description: str
    cv_folds_digest: str
    n_splits: int
    refit_random_state: int
    data_version: str
    data_label: str | None = None
    feature_schema: dict[str, str] | None = None
    artifact_location: str = ""  # resolved, normalized, redacted
    storage_path: str = ""  # resolved by Ray (RAY_STORAGE/default honored)
    max_concurrent_trials: int = 4
    resources_per_trial: str = ""  # canonical JSON of the resolved request
    ray_address: str = ""  # GCS address actually connected to


def open_parent(client: Any, experiment_id: str, info: ParentRunInfo) -> str:
    """Create the session's parent run before anything else (design D2).

    Logs everything known up front; the resolved mode and fallback reason
    are logged later via :func:`log_mode_resolution`, since they are only
    known after seed selection. A session that fails anywhere after this
    point is marked FAILED with its error.
    """
    tags = {
        PARENT_ROLE_TAG: PARENT_ROLE_VALUE,
        "space_definition": info.space_definition,
        "parent_ids": json.dumps(info.parent_ids),
        "estimator_identity": info.estimator_identity,
        "pandas_version": pd.__version__,
    }
    if not info.scorer_complete:
        tags["scorer_description_complete"] = "false"
    if info.feature_schema:
        tags["feature_schema"] = json.dumps(info.feature_schema)
    if info.data_label is not None:
        tags["data_label"] = info.data_label

    run = client.create_run(experiment_id, tags=tags)
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "requested_mode", info.requested_mode)
        client.log_param(run_id, "n_seeds", info.n_seeds)
        client.log_param(run_id, "n_startup_trials", info.n_startup_trials)
        client.log_param(run_id, "n_trials", info.n_trials)
        client.log_param(run_id, "gamma", info.gamma)
        client.log_param(run_id, "protocol", info.protocol)
        client.log_param(run_id, "enable_pruning", info.enable_pruning)
        # ASHA settings are recorded only when the protocol has them
        # (holdout, whether or not pruning is enabled; never cv).
        if info.max_iter is not None:
            client.log_param(run_id, "max_iter", info.max_iter)
            client.log_param(run_id, "grace_period", info.grace_period)
            client.log_param(run_id, "reduction_factor",
                             info.reduction_factor)
        client.log_param(run_id, "scorer", info.scorer_description)
        client.log_param(run_id, "direction", "maximize")
        client.log_param(run_id, "cv", info.cv_description)
        client.log_param(run_id, "cv_folds_digest", info.cv_folds_digest)
        client.log_param(run_id, "n_splits", info.n_splits)
        client.log_param(run_id, "refit_random_state", info.refit_random_state)
        client.log_param(run_id, "space_fingerprint", info.space_fingerprint)
        client.log_param(run_id, "data_version", info.data_version)
        client.log_param(run_id, "artifact_location", info.artifact_location)
        client.log_param(run_id, "storage_path", info.storage_path)
        client.log_param(run_id, "max_concurrent_trials",
                         info.max_concurrent_trials)
        client.log_param(run_id, "resources_per_trial",
                         info.resources_per_trial)
        client.log_param(run_id, "ray_address", info.ray_address)
        if info.data_label is not None:
            client.log_param(run_id, "data_label", info.data_label)
    except BaseException as exc:
        try:
            fail_parent(client, run_id, exc)
        except BaseException:
            pass
        raise
    return run_id


def log_mode_resolution(
    client: Any, run_id: str, mode_run: str, fallback_reason: str | None
) -> None:
    """Record the mode actually run and any fallback, after seed selection."""
    client.log_param(run_id, "mode", mode_run)
    if fallback_reason:
        client.set_tag(run_id, "fallback_reason", fallback_reason)


def finish_parent(client: Any, run_id: str) -> None:
    client.set_terminated(run_id, status="FINISHED")


def fail_parent(client: Any, run_id: str, error: BaseException | str) -> None:
    text = str(error)
    try:
        client.set_tag(run_id, "hpo.error", text[:4000])
    finally:
        client.set_terminated(run_id, status="FAILED")


def mark_score_error(client: Any, run_id: str, error: BaseException) -> None:
    """Record a post-fit scoring error without changing the run's status."""
    client.set_tag(run_id, SCORE_ERROR_TAG, str(error)[:4000])


def mark_promotion_error(client: Any, run_id: str, error: BaseException) -> None:
    """Record a post-fit promotion error without changing the run's status."""
    client.set_tag(run_id, PROMOTION_ERROR_TAG, str(error)[:4000])


def log_test_score(
    client: Any, run_id: str, score: float, *, scorer_description: str,
    step: int,
) -> None:
    """Log one post-fit test score to the completed parent run."""
    client.log_metric(run_id, "test_score", float(score), step=step)
    client.set_tag(run_id, "scorer", scorer_description)


def resolve_storage_path(storage_path: str | None) -> str:
    """Ray's resolved trial-results location (design D7).

    A throwaway ``RunConfig`` resolves the default exactly as the tuning
    engine will (``RAY_STORAGE``, else ``~/ray_results``), so the parent run
    records the real destination rather than a hard-coded guess.
    """
    from ray import tune

    return tune.RunConfig(storage_path=storage_path).storage_path


def mlflow_run_config(tracking_uri: str, experiment_name: str, parent_run_id: str,
                      verbose: int = 0, storage_path: str | None = None) -> Any:
    """RunConfig with the MLflowLoggerCallback that creates nested child runs."""
    from ray import tune
    from ray.air.integrations.mlflow import MLflowLoggerCallback

    class PrestartSafeMLflowLoggerCallback(MLflowLoggerCallback):
        def log_trial_end(self, trial: Any, failed: bool = False) -> None:
            if trial not in self._trial_runs:
                self.log_trial_start(trial)
            super().log_trial_end(trial, failed=failed)

    callback = PrestartSafeMLflowLoggerCallback(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        tags={
            "mlflow.parentRunId": parent_run_id,
            PARENT_ROLE_TAG: "trial",
        },
    )
    kwargs: dict[str, Any] = {}
    if storage_path is not None:
        # Unset means omit, so Ray keeps its own default (design D4).
        kwargs["storage_path"] = storage_path
    return tune.RunConfig(verbose=verbose, callbacks=[callback], **kwargs)


def child_runs(client: Any, parent_run_id: str) -> list[Any]:
    """Child runs nested under the parent, keyed by run name (the trial ID).

    Follows MLflow pagination so sessions with more than one page of child
    runs (default page size 1000) are fully processed.
    """
    parent = client.get_run(parent_run_id)
    runs = []
    page_token = None
    while True:
        page = client.search_runs(
            [parent.info.experiment_id],
            filter_string=f"tags.`mlflow.parentRunId` = '{parent_run_id}'",
            page_token=page_token,
        )
        runs.extend(page)
        page_token = getattr(page, "token", None)
        if not page_token:
            break
    return sorted(runs, key=lambda r: (r.info.start_time or "", r.info.run_id))


def tag_child_runs(
    client: Any,
    parent_run_id: str,
    recorder: Any,
    *,
    max_iter: int | None,
    provenance_by_trial: dict[str, dict[str, Any]] | None = None,
    trial_cpus: int | None = None,
    trial_gpus: float = 0,
) -> None:
    """Record each trial's outcome, training length, effective threads and
    effective devices on its child run.

    Seed trials also record their provenance (parent session, source trial,
    percentile, effective score) on the child run, per the
    experiment-tracking spec. Provenance is keyed by Ray trial ID (see
    match_seed_provenance). The MLflowLoggerCallback names child runs
    ``str(trial)``, which is ``<trainable>_<trial_id>``; we match on the
    trailing trial ID.
    """
    runs = child_runs(client, parent_run_id)
    for record in recorder.records:
        run = next(
            (r for r in runs
             if (r.info.run_name or "").endswith(str(record.trial_id))),
            None,
        )
        if run is None:
            continue
        client.set_tag(run.info.run_id, "hpo.outcome", record.outcome(max_iter))
        # Node placement comes from the trial's own reports (design D7); a
        # trial that failed before its first report has no known node.
        node_id = None
        node_ip = None
        for result in reversed(record.results):
            if node_id is None and result.get("node_id"):
                node_id = result["node_id"]
            if node_ip is None and result.get("node_ip"):
                node_ip = result["node_ip"]
        client.set_tag(run.info.run_id, "hpo.node_id",
                       str(node_id) if node_id else "unknown")
        if node_ip:
            client.set_tag(run.info.run_id, "hpo.node_ip", str(node_ip))
        if record.steps is not None:
            client.set_tag(run.info.run_id, "hpo.training_length",
                           str(record.steps))
        snapshot = record.latest_snapshot()
        if snapshot:
            for name, value in thread_tags(snapshot, trial_cpus).items():
                client.set_tag(run.info.run_id, name, value)
        for name, value in device_tags(record.latest_devices(),
                                       trial_gpus).items():
            client.set_tag(run.info.run_id, name, value)
        if provenance_by_trial:
            provenance = provenance_by_trial.get(str(record.trial_id))
            if provenance:
                client.set_tag(run.info.run_id, "hpo.seed.parent_session_id",
                               str(provenance["parent_session_id"]))
                client.set_tag(run.info.run_id, "hpo.seed.source_trial",
                               str(provenance["source_trial"]))
                client.set_tag(run.info.run_id, "hpo.seed.percentile",
                               str(provenance["percentile"]))
                client.set_tag(run.info.run_id, "hpo.seed.effective_score",
                               str(provenance["effective_score"]))


def build_trials_rows(
    recorder: Any,
    *,
    data_version: str,
    max_iter: int | None,
    provenance_by_trial: dict[str, dict[str, Any]] | None = None,
) -> list[TrialRow]:
    """One trials-table row per trial, with seed provenance attached.

    Provenance is keyed by Ray trial ID and consumed in record order, so a
    later trial that re-proposes a seed's config is not labelled a seed.
    """
    provenance_by_trial = provenance_by_trial or {}
    rows = []
    for i, record in enumerate(recorder.records):
        outcome = record.outcome(max_iter)
        rows.append(
            TrialRow(
                trial_id=f"trial-{i:04d}",
                config=dict(record.config),
                metric=record.metric_value("score"),
                training_length=record.steps,
                outcome=outcome,
                data_version=data_version,
                provenance=provenance_by_trial.get(str(record.trial_id)),
                best_step=(record.best_step if outcome == "completed" else None),
                ray_trial_id=str(record.trial_id),
            )
        )
    return rows


def match_seed_provenance(
    recorder: Any, seeds: list[Any]
) -> dict[str, dict[str, Any]]:
    """Map Ray trial IDs to seed provenance, in trial-start order.

    Seeds are the first len(seeds) PROPOSED configs (Optuna dequeues them
    FIFO), so provenance is assigned in record order and each seed's
    provenance is consumed once: a later trial that happens to re-propose a
    seed's config is not labelled a seed trial.
    """
    remaining = {
        canonical_config(s.config): {
            "parent_session_id": s.session_id,
            "source_trial": s.trial_id,
            "percentile": s.percentile,
            "effective_score": s.effective_score,
        }
        for s in seeds
    }
    by_trial: dict[str, dict[str, Any]] = {}
    for record in recorder.records:
        provenance = remaining.pop(canonical_config(record.config), None)
        if provenance is not None:
            by_trial[str(record.trial_id)] = provenance
    return by_trial


def log_trials_table(client: Any, parent_run_id: str,
                     rows: list[TrialRow]) -> None:
    """Attach the per-session trials table to the parent run as JSONL."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / TRIALS_TABLE_FILE
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps({
                    "trial_id": row.trial_id,
                    "config": row.config,
                    "metric": row.metric,
                    "training_length": row.training_length,
                    "outcome": row.outcome,
                    "data_version": row.data_version,
                    "provenance": row.provenance,
                    "best_step": row.best_step,
                    "ray_trial_id": row.ray_trial_id,
                }) + "\n")
        client.log_artifact(parent_run_id, str(path))


def load_parent_session(client: Any, run_id: str) -> LoadedSession:
    """Load one named parent session for seed selection (design D10).

    Rejects, with an error naming the cause: unknown IDs, sessions that are
    not FINISHED, and sessions without a trials table.
    """
    try:
        run = client.get_run(run_id)
    except Exception as exc:
        raise ValueError(f"parent session '{run_id}' does not exist: {exc}") from exc
    if run.info.status != "FINISHED":
        raise ValueError(
            f"parent session '{run_id}' has status '{run.info.status}'"
            " and cannot provide seeds"
        )
    artifacts = {a.path for a in client.list_artifacts(run_id)}
    if TRIALS_TABLE_FILE not in artifacts:
        raise ValueError(
            f"parent session '{run_id}' has no trials table"
            f" ('{TRIALS_TABLE_FILE}')"
        )

    params = run.data.params
    meta = SessionMeta(
        session_id=run_id,
        start_time=run.info.start_time,
        metric=params.get("scorer", params.get("metric_name", "unknown")),
        # Sessions recorded by the search estimator record direction
        # "maximize"; sessions recorded before it keep their recorded one.
        direction=params.get("direction",
                             params.get("metric_direction", "minimize")),
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        client.download_artifacts(run_id, TRIALS_TABLE_FILE, tmp)
        with (Path(tmp) / TRIALS_TABLE_FILE).open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                decoded = json.loads(line)
                # Trials tables written before this API used best_iteration.
                if "best_step" not in decoded and "best_iteration" in decoded:
                    decoded["best_step"] = decoded.pop("best_iteration")
                rows.append(TrialRow(**decoded))

    space_json = run.data.tags.get("space_definition", "{}")
    space = parse_space_definition(space_json)
    return LoadedSession(
        meta=meta,
        rows=rows,
        space=space,
        space_fingerprint=params.get("space_fingerprint", ""),
        estimator_identity=params.get(
            "estimator_identity",
            run.data.tags.get("estimator_identity", "legacy-lightgbm"),
        ),
    )
