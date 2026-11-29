"""Integration tests for session.run (task 8.1, specs/hpo-modes + tracking)."""

import dataclasses
import json

import pytest

from hpo_template import promotion, session, tracking
from hpo_template.config import SessionSettings
from hpo_template.seeds import canonical_config
from hpo_template.space import Param, Space

NARROW_SPACE = None  # built per-test from the parent's completed configs


def _narrow_space_excluding(fresh_result) -> Space:
    """A space whose learning_rate range excludes every completed trial of
    the parent session, so every candidate seed is filtered out. With two
    or more completed configs the bounds sit inside the largest gap between
    consecutive learning rates; with one, they sit just above it. Robust to
    whichever configs the search proposes and however many trials ASHA
    prunes (at least one trial always completes)."""
    lrs = sorted({r.config["learning_rate"] for r in fresh_result.rows
                  if r.outcome == "completed"})
    assert len(lrs) >= 1, "fixture sanity: at least one trial must complete"
    if len(lrs) == 1:
        lo, hi = lrs[0] * 1.2, lrs[0] * 1.3
    else:
        width, a, b = max((b - a, a, b) for a, b in zip(lrs, lrs[1:]))
        lo = a + width * 0.4
        hi = b - width * 0.4
    return Space([
        Param("learning_rate", "logfloat", low=lo, high=hi),
        Param("num_leaves", "int", low=2, high=64),
        Param("reg_alpha", "logfloat", low=1e-8, high=10.0, default=1e-3),
    ])

NO_REGALPHA_SPACE = Space([
    Param("learning_rate", "logfloat", low=0.01, high=0.3),
    Param("num_leaves", "int", low=2, high=64),
])


@pytest.fixture()
def env(tmp_path, tiny_user_config):
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    client = tracking.make_client(tracking_uri)
    exp_id = tracking.ensure_experiment(client, tiny_user_config.experiment_name)
    tiny_user_config = dataclasses.replace(
        tiny_user_config,
        experiment_name=tiny_user_config.experiment_name,
    )
    return {
        "uri": tracking_uri,
        "client": client,
        "exp_id": exp_id,
        "user_cfg": tiny_user_config,
    }


def _runs(env):
    """Parent runs only (children are nested trials, not sessions)."""
    from mlflow.entities import ViewType

    runs = env["client"].search_runs([env["exp_id"]], run_view_type=ViewType.ALL)
    return [r for r in runs
            if r.data.tags.get(tracking.PARENT_ROLE_TAG) == tracking.PARENT_ROLE_VALUE]


def _failed_parents(env):
    return [r for r in _runs(env) if r.info.status == "FAILED"]


def test_fresh_warm_greedy_sequence(env):
    user_cfg = env["user_cfg"]

    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4, label="m1", seed=11),
        user_cfg, tracking_uri=env["uri"],
    )
    assert fresh.mode_run == "fresh"
    assert fresh.fallback_reason is None
    assert len(fresh.rows) == 4
    assert fresh.promotion.decision == promotion.DECISION_FIRST
    run = env["client"].get_run(fresh.parent_run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["mode"] == "fresh"

    warm = session.run(
        SessionSettings(mode="warm", n=2, m=1, budget=5,
                        parents=[fresh.parent_run_id], seed=12),
        user_cfg, tracking_uri=env["uri"],
    )
    assert warm.mode_run == "warm"
    assert len(warm.rows) == 5
    seed_rows = [r for r in warm.rows if r.provenance]
    eligible_fresh = {
        canonical_config(r.config) for r in fresh.rows if r.outcome == "completed"
    }
    expected_warm_seeds = min(2, len(eligible_fresh))
    assert len(seed_rows) == expected_warm_seeds
    assert warm.seed_shortfall == 2 - expected_warm_seeds
    assert seed_rows[0].provenance["parent_session_id"] == fresh.parent_run_id
    assert warm.promotion.decision in (
        promotion.DECISION_CHALLENGER,
        promotion.DECISION_RETAINED,
    )

    greedy = session.run(
        SessionSettings(mode="greedy", n=2, parents=[warm.parent_run_id], seed=13),
        user_cfg, tracking_uri=env["uri"],
    )
    assert greedy.mode_run == "greedy"
    eligible_warm = {
        canonical_config(r.config) for r in warm.rows if r.outcome == "completed"
    }
    expected_greedy_seeds = min(2, len(eligible_warm))
    assert len(greedy.rows) == expected_greedy_seeds
    assert greedy.seed_shortfall == 2 - expected_greedy_seeds
    assert all(r.outcome == "completed" for r in greedy.rows)

    # All three parents are usable seed sources.
    for result in (fresh, warm, greedy):
        loaded = tracking.load_parent_session(env["client"], result.parent_run_id)
        assert len(loaded.rows) == len(result.rows)


def test_warm_falls_back_to_fresh_when_seeds_filtered(env):
    user_cfg = env["user_cfg"]
    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4),
        user_cfg, tracking_uri=env["uri"],
    )
    narrow_cfg = dataclasses.replace(
        user_cfg, space=_narrow_space_excluding(fresh))
    warm = session.run(
        SessionSettings(mode="warm", n=2, m=1, budget=4,
                        parents=[fresh.parent_run_id], seed=21),
        narrow_cfg, tracking_uri=env["uri"],
    )
    assert warm.mode_run == "fresh"
    assert warm.fallback_reason == "no usable seeds"
    run = env["client"].get_run(warm.parent_run_id)
    assert run.data.params["requested_mode"] == "warm"
    assert run.data.params["mode"] == "fresh"
    assert run.data.tags["fallback_reason"] == "no usable seeds"
    # each dropped seed is recorded with the offending hyperparameter
    completed = [r for r in fresh.rows if r.outcome == "completed"]
    drops = json.loads(run.data.params["seed_drops"])
    assert int(run.data.params["seed_dropped"]) == len(completed) == len(drops)
    assert all(d["hyperparameter"] == "learning_rate" for d in drops)
    assert all(d["parent_session_id"] == fresh.parent_run_id for d in drops)


def test_greedy_fails_before_trials_when_seeds_filtered(env):
    user_cfg = env["user_cfg"]
    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4),
        user_cfg, tracking_uri=env["uri"],
    )
    narrow_cfg = dataclasses.replace(
        user_cfg, space=_narrow_space_excluding(fresh))
    with pytest.raises(ValueError, match="no usable seed"):
        session.run(
            SessionSettings(mode="greedy", n=2, parents=[fresh.parent_run_id]),
            narrow_cfg, tracking_uri=env["uri"],
        )
    # The failure is recorded: one new FAILED parent, no trials run.
    failed = _failed_parents(env)
    assert len(failed) == 1
    assert "no usable seed" in failed[0].data.tags["hpo.error"]
    assert "mode" not in failed[0].data.params  # failed before mode resolution


def test_greedy_fails_when_forced_fresh_names_removed_hyperparameter(env):
    user_cfg = env["user_cfg"]
    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4),
        user_cfg, tracking_uri=env["uri"],
    )
    reduced_cfg = dataclasses.replace(user_cfg, space=NO_REGALPHA_SPACE)
    with pytest.raises(ValueError, match="reg_alpha"):
        session.run(
            SessionSettings(mode="greedy", n=2, parents=[fresh.parent_run_id]),
            reduced_cfg, tracking_uri=env["uri"],
        )
    failed = _failed_parents(env)
    assert len(failed) == 1
    assert "reg_alpha" in failed[0].data.tags["hpo.error"]


def test_unknown_parent_rejected_naming_id(env):
    user_cfg = env["user_cfg"]
    with pytest.raises(ValueError, match="no-such-parent"):
        session.run(
            SessionSettings(mode="warm", n=1, m=1, budget=3,
                            parents=["no-such-parent"]),
            user_cfg, tracking_uri=env["uri"],
        )
    failed = _failed_parents(env)
    assert len(failed) == 1
    assert "no-such-parent" in failed[0].data.tags["hpo.error"]


def test_loader_failure_records_failed_parent(env, tmp_path):
    import pandas as pd

    from hpo_template.data import SplitConfig

    bad_cfg = dataclasses.replace(
        env["user_cfg"],
        loader=lambda: pd.DataFrame({"wrong": [1]}),  # no time/target columns
        split=SplitConfig(val_window=1, test_window=1),
    )
    with pytest.raises(ValueError, match="missing required column"):
        session.run(
            SessionSettings(mode="fresh", m=1, budget=2),
            bad_cfg, tracking_uri=env["uri"],
        )
    failed = _failed_parents(env)
    assert len(failed) == 1
    assert "missing required column" in failed[0].data.tags["hpo.error"]


def test_unrunnable_champion_fails_before_any_trial(env):
    """Forced-fresh warm session (reg_alpha removed) whose champion used
    reg_alpha: promotion is bound to fail, so the session stops before
    tuning, with no trials, no trials table, and the parent FAILED."""
    user_cfg = env["user_cfg"]
    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4),
        user_cfg, tracking_uri=env["uri"],
    )
    reduced_cfg = dataclasses.replace(user_cfg, space=NO_REGALPHA_SPACE)
    with pytest.raises(ValueError, match="reg_alpha.*allow-no-baseline"):
        session.run(
            SessionSettings(mode="warm", n=1, m=1, budget=3,
                            parents=[fresh.parent_run_id]),
            reduced_cfg, tracking_uri=env["uri"],
        )
    failed = _failed_parents(env)
    assert len(failed) == 1
    assert "reg_alpha" in failed[0].data.tags["hpo.error"]
    failed_id = failed[0].info.run_id
    assert tracking.child_runs(env["client"], failed_id) == []
    artifacts = {a.path for a in env["client"].list_artifacts(failed_id)}
    assert tracking.TRIALS_TABLE_FILE not in artifacts


def test_forced_fresh_with_allow_no_baseline_promotes(env):
    """The same forced-fresh session succeeds when promotion without a
    baseline is allowed, and records that decision."""
    user_cfg = env["user_cfg"]
    fresh = session.run(
        SessionSettings(mode="fresh", m=2, budget=4),
        user_cfg, tracking_uri=env["uri"],
    )
    reduced_cfg = dataclasses.replace(user_cfg, space=NO_REGALPHA_SPACE)
    result = session.run(
        SessionSettings(mode="warm", n=1, m=1, budget=3,
                        parents=[fresh.parent_run_id], allow_no_baseline=True),
        reduced_cfg, tracking_uri=env["uri"],
    )
    assert result.requested_mode == "warm"
    assert result.mode_run == "fresh"
    assert "reg_alpha" in result.fallback_reason
    assert result.promotion.decision == promotion.DECISION_NO_BASELINE
    assert _failed_parents(env) == []
