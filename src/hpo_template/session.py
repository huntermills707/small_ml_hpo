"""Orchestrates one session end to end (design D11).

Order of operations, and what gets recorded where:

1. Validate settings and the scoring metric — validation rejections record
   nothing.
2. Open the parent run. From here on, any failure marks the parent FAILED
   with the error text (including Ctrl-C, via BaseException).
   Then check that the current champion's config is runnable under the
   current space (or that ``allow_no_baseline`` is set): promotion would
   otherwise fail only after the whole trial budget is spent.
3. Prepare the data snapshot; log its version and feature schema.
4. For warm/greedy: load the named parent sessions, check search-space
   compatibility, and select seeds. A warm session with nothing usable falls
   back to fresh, keeping ``m`` and budget; a greedy session in that situation
   fails. The resolved mode and fallback reason are logged.
5. Tune, tag child runs (with seed provenance), log the trials table.
6. Promotion — errors mark the parent FAILED.
7. Only on full success is the parent marked FINISHED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from hpo_template import promotion, tracking, tuning
from hpo_template.config import SessionSettings, UserConfig
from hpo_template.data import prepare_snapshot
from hpo_template.seeds import Candidate, select_seeds
from hpo_template.space import check_compatibility


@dataclass
class SessionResult:
    parent_run_id: str
    mode_run: str
    requested_mode: str
    fallback_reason: str | None
    data_version: str
    data_label: str | None
    rows: list[Any]
    promotion: promotion.PromotionOutcome
    seed_shortfall: int
    seed_drops: int


def run(
    settings: SessionSettings,
    user_cfg: UserConfig,
    *,
    tracking_uri: str,
    max_concurrent: int | None = None,
) -> SessionResult:
    """Run one session.

    Validation rejections (bad mode, unscorable metric) record nothing. Every
    failure after the parent run is opened is recorded as a FAILED parent.
    """
    # 1. Validate before anything is recorded.
    settings.validate()
    promotion.assert_scorable(user_cfg.metric.name)

    client = tracking.make_client(tracking_uri)
    experiment_id = tracking.ensure_experiment(client, user_cfg.experiment_name)

    # 2. Parent run first (design D11); everything below is recorded.
    parent_id = tracking.open_parent(
        client, experiment_id,
        settings=settings,
        parent_ids=list(settings.parents),
        user_cfg=user_cfg,
        space=user_cfg.space,
    )
    try:
        # 2b. A session whose promotion is bound to fail stops before tuning.
        promotion.require_runnable_baseline(
            client, user_cfg.model_name, user_cfg.space, settings
        )

        # 3. Data.
        prepared = prepare_snapshot(
            user_cfg.loader(),
            user_cfg.split,
            user_cfg.time_col,
            user_cfg.target_col,
            hook=user_cfg.hook,
            label=settings.label,
        )
        tracking.log_data_info(client, parent_id, prepared)

        # 4. Seeds for warm/greedy.
        mode_run = settings.mode
        fallback_reason: str | None = None
        seeds: list[Candidate] = []
        seed_shortfall = 0
        seed_drops = 0
        if settings.mode in ("warm", "greedy"):
            sessions = [tracking.load_parent_session(client, pid)
                        for pid in settings.parents]
            force_reasons = []
            defaults_by_session: dict[str, dict[str, Any]] = {}
            for loaded in sessions:
                compat = check_compatibility(
                    loaded.space, user_cfg.space, settings.policy
                ).with_parent(loaded.meta.session_id)
                if compat.force_fresh:
                    force_reasons.append(compat.reason or "incompatible search space")
                defaults_by_session[loaded.meta.session_id] = compat.added_defaults

            if force_reasons:
                reason = "; ".join(force_reasons)
                if settings.mode == "greedy":
                    raise ValueError(
                        f"greedy session cannot start; a fresh start is forced: {reason}"
                    )
                mode_run = "fresh"
                fallback_reason = reason
            else:
                selection = select_seeds(
                    [(s.meta, s.rows) for s in sessions],
                    n=settings.n,
                    gamma=settings.gamma,
                    space=user_cfg.space,
                    defaults_by_session=defaults_by_session,
                )
                seeds = selection.seeds
                seed_shortfall = selection.shortfall
                seed_drops = len(selection.drops)
                if selection.drops:
                    # The spec requires recording each drop with the
                    # hyperparameter that caused it.
                    client.log_param(
                        parent_id, "seed_drops",
                        json.dumps([
                            {
                                "parent_session_id": d.session_id,
                                "source_trial": d.trial_id,
                                "hyperparameter": d.hyperparameter,
                            }
                            for d in selection.drops
                        ]),
                    )
                if not seeds:
                    if settings.mode == "greedy":
                        raise ValueError(
                            "greedy session has no usable seed configs "
                            f"({seed_drops} dropped by the search-space check)"
                        )
                    mode_run = "fresh"
                    fallback_reason = "no usable seeds"

        tracking.log_mode_resolution(client, parent_id, mode_run, fallback_reason)
        if seed_shortfall:
            client.log_param(parent_id, "seed_shortfall", seed_shortfall)
        if seed_drops:
            client.log_param(parent_id, "seed_dropped", seed_drops)

        # 5. Tuning + trials table.
        run_cfg = tracking.mlflow_run_config(
            tracking_uri, user_cfg.experiment_name, parent_id
        )
        kwargs = {}
        if max_concurrent is not None:
            kwargs["max_concurrent"] = max_concurrent
        _, recorder = tuning.run_tuning(
            mode_run, user_cfg, prepared, settings, seeds,
            run_config=run_cfg, **kwargs,
        )
        provenance_by_trial = tracking.match_seed_provenance(recorder, seeds)
        tracking.tag_child_runs(
            client, parent_id, recorder,
            num_boost_round=user_cfg.num_boost_round,
            provenance_by_trial=provenance_by_trial,
        )
        rows = tracking.build_trials_rows(
            recorder,
            metric_name=user_cfg.metric.name,
            data_version=prepared.version,
            num_boost_round=user_cfg.num_boost_round,
            provenance_by_trial=provenance_by_trial,
        )
        tracking.log_trials_table(client, parent_id, rows)

        # 6. Promotion.
        outcome = promotion.run(
            client,
            parent_run_id=parent_id,
            model_name=user_cfg.model_name,
            rows=rows,
            data=prepared,
            user_cfg=user_cfg,
            space=user_cfg.space,
            settings=settings,
        )
    except BaseException as exc:
        tracking.fail_parent(client, parent_id, exc)
        raise

    # 7. Success.
    tracking.finish_parent(client, parent_id)
    return SessionResult(
        parent_run_id=parent_id,
        mode_run=mode_run,
        requested_mode=settings.mode,
        fallback_reason=fallback_reason,
        data_version=prepared.version,
        data_label=prepared.label,
        rows=rows,
        promotion=outcome,
        seed_shortfall=seed_shortfall,
        seed_drops=seed_drops,
    )
