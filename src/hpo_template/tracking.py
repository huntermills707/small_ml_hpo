"""MLflow parent/child runs, trials table, reading parent sessions.

Design D7:
- one parent run per session, opened before tuning, status set explicitly
  (FINISHED only after promotion succeeds, FAILED with the error text
  otherwise);
- child runs come from ``MLflowLoggerCallback`` with the
  ``mlflow.parentRunId`` tag (what the MLflow UI uses for nesting);
- the trials table is built on the driver from the TrialRecorder and logged
  as ``trials.jsonl`` on the parent run — one artifact download per named
  parent instead of searching child runs;
- seed selection reads parent sessions back from their trials tables.

MLflow 3.18 notes: filesystem tracking stores require
``MLFLOW_ALLOW_FILE_STORE=true`` (handled in :func:`configure`); we use the
``MlflowClient`` API throughout, since parts of the fluent API were removed.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hpo_template.seeds import SessionMeta, TrialRow, canonical_config
from hpo_template.space import Space
from hpo_template.tuning import TrialRecorder

TRIALS_TABLE_FILE = "trials.jsonl"
PARENT_ROLE_TAG = "hpo.role"
PARENT_ROLE_VALUE = "parent"


@dataclass
class LoadedSession:
    """A parent session loaded for seed selection (design D10)."""

    meta: SessionMeta
    rows: list[TrialRow]
    space: Space
    space_fingerprint: str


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


def ensure_experiment(client: Any, name: str) -> str:
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        return client.create_experiment(name)
    return experiment.experiment_id


def open_parent(
    client: Any,
    experiment_id: str,
    *,
    settings: Any,
    parent_ids: list[str],
    user_cfg: Any,
    space: Space,
    prepared: Any | None = None,
) -> str:
    """Create the session's parent run before anything else (design D11).

    Logs everything known up front; the data identity and the resolved
    mode/fallback are logged later via :func:`log_data_info` and
    :func:`log_mode_resolution`, since both are only known after data
    preparation and seed selection. A session that fails anywhere after this
    point is marked FAILED with its error (see session.run).
    """
    tags = {
        PARENT_ROLE_TAG: PARENT_ROLE_VALUE,
        "space_definition": json.dumps(space.to_dicts()),
        "parent_ids": json.dumps(parent_ids),
        "pandas_version": pd.__version__,
    }
    if prepared is not None:
        tags["feature_schema"] = json.dumps(prepared.feature_schema)
        if prepared.label is not None:
            tags["data_label"] = prepared.label

    run = client.create_run(experiment_id, tags=tags)
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "requested_mode", settings.mode)
        client.log_param(run_id, "n", settings.n)
        client.log_param(run_id, "m", settings.m)
        client.log_param(run_id, "budget", settings.budget)
        client.log_param(run_id, "gamma", settings.gamma)
        client.log_param(run_id, "metric_name", user_cfg.metric.name)
        client.log_param(run_id, "metric_direction", user_cfg.metric.direction)
        client.log_param(run_id, "space_fingerprint", space.fingerprint())
        client.log_param(run_id, "num_boost_round", user_cfg.num_boost_round)
        if prepared is not None:
            client.log_param(run_id, "data_version", prepared.version)
            if prepared.label is not None:
                client.log_param(run_id, "data_label", prepared.label)
    except BaseException as exc:
        try:
            fail_parent(client, run_id, exc)
        except BaseException:
            pass
        raise
    return run_id


def log_data_info(client: Any, run_id: str, prepared: Any) -> None:
    """Record the prepared snapshot's identity once data prep succeeds."""
    client.log_param(run_id, "data_version", prepared.version)
    client.set_tag(run_id, "feature_schema", json.dumps(prepared.feature_schema))
    if prepared.label is not None:
        client.log_param(run_id, "data_label", prepared.label)
        client.set_tag(run_id, "data_label", prepared.label)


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


def mlflow_run_config(tracking_uri: str, experiment_name: str, parent_run_id: str) -> Any:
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
    return tune.RunConfig(verbose=0, callbacks=[callback])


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
    recorder: TrialRecorder,
    *,
    num_boost_round: int,
    provenance_by_trial: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Record each trial's outcome and training length on its child run.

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
        client.set_tag(run.info.run_id, "hpo.outcome", record.outcome(num_boost_round))
        client.set_tag(run.info.run_id, "hpo.training_length",
                       str(record.training_iteration))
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
    recorder: TrialRecorder,
    *,
    metric_name: str,
    data_version: str,
    num_boost_round: int,
    provenance_by_trial: dict[str, dict[str, Any]] | None = None,
) -> list[TrialRow]:
    """One trials-table row per trial, with seed provenance attached.

    Provenance is keyed by Ray trial ID and consumed in record order, so a
    later trial that re-proposes a seed's config is not labelled a seed.
    """
    provenance_by_trial = provenance_by_trial or {}
    rows = []
    for i, record in enumerate(recorder.records):
        config = dict(record.config)
        provenance = provenance_by_trial.get(str(record.trial_id))
        rows.append(
            TrialRow(
                trial_id=f"trial-{i:04d}",
                config=config,
                metric=record.metric_value(metric_name),
                training_length=record.training_iteration,
                outcome=record.outcome(num_boost_round),
                data_version=data_version,
                provenance=provenance,
                best_iteration=(record.best_iteration
                                if record.outcome(num_boost_round) == "completed"
                                else None),
                ray_trial_id=str(record.trial_id),
            )
        )
    return rows


def match_seed_provenance(
    recorder: TrialRecorder, seeds: list[Any]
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
                    "best_iteration": row.best_iteration,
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
        metric=params.get("metric_name", "unknown"),
        direction=params.get("metric_direction", "minimize"),
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        client.download_artifacts(run_id, TRIALS_TABLE_FILE, tmp)
        with (Path(tmp) / TRIALS_TABLE_FILE).open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(TrialRow(**json.loads(line)))

    space_dicts = json.loads(run.data.tags.get("space_definition", "[]"))
    space = Space.from_dicts(space_dicts)
    return LoadedSession(
        meta=meta,
        rows=rows,
        space=space,
        space_fingerprint=params.get("space_fingerprint", ""),
    )
