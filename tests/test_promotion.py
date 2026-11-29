"""Tests for promotion.py (tasks 7.1-7.2, specs/model-promotion)."""

import dataclasses
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from hpo_template import promotion, tracking
from hpo_template.config import SessionSettings
from hpo_template.seeds import TrialRow
from hpo_template.space import Param, Space

GOOD = {"learning_rate": 0.05, "num_leaves": 8, "reg_alpha": 1e-3}
BAD = {"learning_rate": 0.05, "num_leaves": 8, "reg_alpha": 10.0}

SPACE = Space([
    Param("learning_rate", "logfloat", low=0.01, high=0.3),
    Param("num_leaves", "int", low=8, high=64),
    Param("reg_alpha", "logfloat", low=1e-8, high=10.0, default=1e-3),
])

MODEL = "hpo_champion"


def row(config, metric, length=25, outcome="completed", trial="trial-0000"):
    return TrialRow(trial_id=trial, config=dict(config), metric=metric,
                    training_length=length, outcome=outcome, data_version="v1")


@pytest.fixture()
def env(tmp_path, tiny_user_config, tiny_prepared):
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    client = tracking.make_client(tracking_uri)
    exp_id = client.create_experiment(
        "hpo", artifact_location=f"file://{tmp_path}/artifacts"
    )
    return {
        "client": client,
        "uri": tracking_uri,
        "exp_id": exp_id,
        "user_cfg": tiny_user_config,
        "data": tiny_prepared,
        "space": SPACE,
    }


def _run(env, rows, settings, user_cfg=None, space=None, model=MODEL):
    """Run promotion on a fresh parent run; returns (outcome, parent_run_id)."""
    parent = env["client"].create_run(env["exp_id"])
    outcome = promotion.run(
        env["client"],
        parent_run_id=parent.info.run_id,
        model_name=model,
        rows=rows,
        data=env["data"],
        user_cfg=user_cfg or env["user_cfg"],
        space=space or env["space"],
        settings=settings,
    )
    return outcome, parent.info.run_id


def _settings(mode="fresh", allow_no_baseline=False):
    from hpo_template.config import SessionSettings

    return SessionSettings(mode=mode, m=1, budget=2, allow_no_baseline=allow_no_baseline)


# --- 7.1 challenger selection, runnable check, training length --------------

def test_pick_challenger_best_completed():
    rows = [row(GOOD, 1.0), row(BAD, 0.5, outcome="pruned", trial="t1"),
            row(GOOD, 2.0, trial="t2")]
    assert promotion.pick_challenger(rows, "minimize").metric == 1.0
    assert promotion.pick_challenger(rows, "maximize").metric == 2.0


def test_no_completed_trials_fails():
    rows = [row(GOOD, 1.0, outcome="pruned"), row(GOOD, 2.0, outcome="failed", trial="t1")]
    with pytest.raises(ValueError, match="no trial completed"):
        promotion.pick_challenger(rows, "minimize")


def test_champion_runnable_checks():
    ok, filled, offending = promotion.check_champion_runnable(GOOD, SPACE, "defaults")
    assert ok and offending is None

    # value outside current bounds is still runnable
    narrow = Space([
        Param("learning_rate", "logfloat", low=0.01, high=0.1),
        Param("num_leaves", "int", low=8, high=64),
        Param("reg_alpha", "logfloat", low=1e-8, high=1.0, default=1e-3),
    ])
    ok, _, offending = promotion.check_champion_runnable(
        {"learning_rate": 0.2, "num_leaves": 8, "reg_alpha": 1e-3}, narrow, "defaults"
    )
    assert ok

    # removed hyperparameter is not runnable
    ok, _, offending = promotion.check_champion_runnable(
        {**GOOD, "min_child_samples": 5}, SPACE, "defaults"
    )
    assert not ok and offending == "min_child_samples"

    # added hyperparameter filled from a declared default is runnable
    wider = Space([*SPACE, Param("bagging_fraction", "float", low=0.5, high=1.0, default=1.0)])
    ok, filled, _ = promotion.check_champion_runnable(GOOD, wider, "defaults")
    assert ok and filled["bagging_fraction"] == 1.0

    # added hyperparameter without a default is not runnable
    wider_nodefault = Space([*SPACE, Param("bagging_fraction", "float", low=0.5, high=1.0)])
    ok, _, offending = promotion.check_champion_runnable(GOOD, wider_nodefault, "defaults")
    assert not ok and offending == "bagging_fraction"


def test_champion_runnable_respects_policy():
    wider = Space([*SPACE, Param("bagging_fraction", "float", low=0.5, high=1.0, default=1.0)])
    # defaults policy: declared defaults are filled in
    ok, filled, _ = promotion.check_champion_runnable(GOOD, wider, "defaults")
    assert ok and filled["bagging_fraction"] == 1.0
    # fresh policy: added hyperparameters are NOT filled; champion is unrunnable
    ok, _, offending = promotion.check_champion_runnable(GOOD, wider, "fresh")
    assert not ok and offending == "bagging_fraction"


def test_champion_without_config_tag_fails_loudly(env):
    _run(env, [row(GOOD, 1.0)], _settings())  # version 1, properly tagged
    client = env["client"]
    # A version without the config tag, manually aliased as champion.
    source = client.get_model_version(MODEL, 1).source
    untagged = client.create_model_version(MODEL, source=source)
    client.set_registered_model_alias(MODEL, "champion", untagged.version)
    with pytest.raises(ValueError, match="config tag"):
        promotion.get_champion(client, MODEL)


def test_determine_training_length_reuses_completed_trial(env):
    rows = [row(GOOD, metric=1.0, length=7)]
    length = promotion.determine_training_length(
        GOOD, env["data"], rows,
        fixed_params=env["user_cfg"].fixed_params, metric_name="rmse",
        num_boost_round=30, early_stopping_rounds=8, seed=0,
    )
    assert length == 7  # no validation fit needed


def test_determine_training_length_prefers_best_iteration(env):
    # design D8: reuse the trial's best iteration, not the round count
    rows = [row(GOOD, metric=1.0, length=30)]
    rows[0].best_iteration = 7
    length = promotion.determine_training_length(
        GOOD, env["data"], rows,
        fixed_params=env["user_cfg"].fixed_params, metric_name="rmse",
        num_boost_round=30, early_stopping_rounds=8, seed=0,
    )
    assert length == 7


def test_determine_training_length_validation_fit(env):
    length = promotion.determine_training_length(
        GOOD, env["data"], rows=[],
        fixed_params=env["user_cfg"].fixed_params, metric_name="rmse",
        num_boost_round=30, early_stopping_rounds=8, seed=0,
    )
    assert 1 <= length <= 30


def test_beats_margin_and_direction():
    assert promotion.beats(41.0, 42.0, 0.5, "minimize")
    assert not promotion.beats(41.8, 42.0, 0.5, "minimize")
    assert promotion.beats(0.9, 0.8, 0.05, "maximize")
    assert not promotion.beats(0.83, 0.8, 0.05, "maximize")


# --- 7.2 registry handling ---------------------------------------------------

def _versions(client, model=MODEL):
    return [v.version for v in client.search_model_versions(f"name='{model}'")]


def test_first_promotion(env):
    outcome, parent_run_id = _run(env, [row(GOOD, 1.0)], _settings())
    assert outcome.decision == promotion.DECISION_FIRST
    assert outcome.champion_version == 1
    assert outcome.challenger_test is not None and outcome.challenger_test > 0
    assert outcome.champion_test is None  # no comparison on first promotion

    client = env["client"]
    alias = client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 1
    tags = client.get_model_version(MODEL, 1).tags
    assert json.loads(tags["config"]) == GOOD
    assert tags["data_version"] == env["data"].version
    assert tags["session_id"] == parent_run_id
    assert tags["decision"] == promotion.DECISION_FIRST
    assert tags["challenger_test_score"] != "None"
    assert client.get_run(parent_run_id).data.params["champion_version"] == "1"


def test_challenger_promoted_then_config_read_back(env):
    # Champion starts as the clearly-bad config.
    _run(env, [row(BAD, 5.0)], _settings())  # first promotion, version 1
    champ = promotion.get_champion(env["client"], MODEL)
    assert champ.config == BAD

    outcome, _ = _run(env, [row(GOOD, 1.0, trial="t1")], _settings())
    assert outcome.decision == promotion.DECISION_CHALLENGER
    assert outcome.champion_version == 2
    assert outcome.challenger_test < outcome.champion_test

    alias = env["client"].get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 2
    tags = env["client"].get_model_version(MODEL, 2).tags
    assert json.loads(tags["config"]) == GOOD
    assert tags["champion_test_score"] != "None"
    assert tags["challenger_test_score"] != "None"


def test_champion_retained_still_gains_a_version(env):
    _run(env, [row(GOOD, 1.0)], _settings())
    big_margin = dataclasses.replace(env["user_cfg"], promotion_margin=1e9)
    outcome, _ = _run(env, [row(BAD, 2.0, trial="t1")], _settings(), user_cfg=big_margin)
    assert outcome.decision == promotion.DECISION_RETAINED
    assert outcome.champion_version == 2
    assert sorted(_versions(env["client"])) == [1, 2]
    alias = env["client"].get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 2  # new version, trained on the current snapshot
    tags = env["client"].get_model_version(MODEL, 2).tags
    assert json.loads(tags["config"]) == GOOD
    assert tags["decision"] == promotion.DECISION_RETAINED


def test_champion_removed_hyperparameter_fails_and_registry_unchanged(env):
    _run(env, [row(GOOD, 1.0)], _settings())
    reduced = Space([p for p in SPACE if p.name != "reg_alpha"])
    with pytest.raises(ValueError, match="reg_alpha"):
        _run(env, [row(GOOD, 0.5, trial="t1")], _settings(), space=reduced)
    assert _versions(env["client"]) == [1]  # unchanged


def test_promoted_without_baseline_when_allowed(env):
    _run(env, [row(GOOD, 1.0)], _settings())
    reduced = Space([p for p in SPACE if p.name != "reg_alpha"])
    outcome, _ = _run(env, [row(GOOD, 0.5, trial="t1")],
                      _settings(allow_no_baseline=True), space=reduced)
    assert outcome.decision == promotion.DECISION_NO_BASELINE
    assert outcome.challenger_test is not None  # refit model is scored
    assert outcome.champion_test is None
    assert outcome.champion_version == 2
    alias = env["client"].get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 2


def test_margin_boundary_retains_champion(env):
    _run(env, [row(BAD, 1.0)], _settings())
    # Challenger genuinely better on test, but force an enormous margin.
    big_margin = dataclasses.replace(env["user_cfg"], promotion_margin=1e9)
    outcome, _ = _run(env, [row(GOOD, 0.1, trial="t1")], _settings(), user_cfg=big_margin)
    assert outcome.decision == promotion.DECISION_RETAINED


# --- coderabbit-review regressions ------------------------------------------

def test_lightgbm_metric_aliases_scorable():
    assert promotion.score_metric("l1", [1.0, 2.0], [1.5, 2.5]) == \
        promotion.score_metric("mae", [1.0, 2.0], [1.5, 2.5])
    assert promotion.score_metric("l2", [1.0, 2.0], [1.5, 2.5]) == \
        promotion.score_metric("mse", [1.0, 2.0], [1.5, 2.5])
    promotion.assert_scorable("l1")
    with pytest.raises(ValueError, match="unsupported_metric"):
        promotion.assert_scorable("unsupported_metric")


def test_unscorable_metric_rejected_before_session(tmp_path, tiny_user_config):
    from hpo_template import session
    from hpo_template.config import MetricConfig

    bad_cfg = dataclasses.replace(
        tiny_user_config, metric=MetricConfig(name="auc", direction="maximize")
    )
    with pytest.raises(ValueError, match="auc"):
        session.run(
            SessionSettings(mode="fresh", m=1, budget=2),
            bad_cfg, tracking_uri=f"sqlite:///{tmp_path}/m.db",
        )


@pytest.mark.parametrize("alias", sorted(promotion.ITER_COUNT_ALIASES))
def test_iteration_aliases_do_not_override_refit_length(env, alias):
    fixed = {**env["user_cfg"].fixed_params, alias: 100}
    booster = promotion.refit(
        GOOD, env["data"], fixed_params=fixed,
        metric_name="rmse", length=5, seed=0,
    )
    assert booster.num_trees() == 5


def test_iteration_aliases_do_not_override_validation_fit_length(env):
    fixed = {**env["user_cfg"].fixed_params, "num_rounds": 100}
    length = promotion.determine_training_length(
        GOOD, env["data"], rows=[], fixed_params=fixed, metric_name="rmse",
        num_boost_round=7, early_stopping_rounds=1000, seed=0,
    )
    assert length == 7


def test_get_champion_propagates_unexpected_errors(env):
    class FlakyClient:
        def get_model_version_by_alias(self, *a, **k):
            raise RuntimeError("registry unavailable")

    with pytest.raises(RuntimeError, match="registry unavailable"):
        promotion.get_champion(FlakyClient(), MODEL)


def test_alias_moves_only_after_tags_written(env):
    _run(env, [row(GOOD, 1.0)], _settings())  # version 1 champion
    client = env["client"]
    original = client.get_model_version_by_alias(MODEL, "champion").version

    real_set_tag = client.set_model_version_tag

    def failing_set_tag(name, version, key, value):
        if key == "config":
            raise RuntimeError("tag store failed")
        return real_set_tag(name, version, key, value)

    client.set_model_version_tag = failing_set_tag
    try:
        with pytest.raises(RuntimeError, match="tag store failed"):
            _run(env, [row(BAD, 2.0, trial="t1")], _settings())
    finally:
        client.set_model_version_tag = real_set_tag
    # the champion alias must still point at the previous version
    assert client.get_model_version_by_alias(MODEL, "champion").version == original


def test_parent_logging_failure_leaves_champion_alias_unchanged(env, monkeypatch):
    _run(env, [row(GOOD, 1.0)], _settings())
    client = env["client"]
    original = client.get_model_version_by_alias(MODEL, "champion").version
    real_log_param = client.log_param

    def failing_log_param(run_id, key, value):
        if key == "promotion_decision":
            raise RuntimeError("parent log failed")
        return real_log_param(run_id, key, value)

    monkeypatch.setattr(client, "log_param", failing_log_param)
    with pytest.raises(RuntimeError, match="parent log failed"):
        _run(env, [row(BAD, 2.0, trial="t1")], _settings())
    assert client.get_model_version_by_alias(MODEL, "champion").version == original


def test_overlapping_promotions_are_serialized(env, monkeypatch):
    client = env["client"]
    parents = [client.create_run(env["exp_id"]).info.run_id for _ in range(2)]
    real_get_champion = promotion.get_champion
    guard = threading.Lock()
    active = 0
    max_active = 0

    def slow_get_champion(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.1)
            return real_get_champion(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(promotion, "get_champion", slow_get_champion)
    barrier = threading.Barrier(2)

    def promote(parent_run_id, config, trial_id):
        barrier.wait()
        return promotion.run(
            client,
            parent_run_id=parent_run_id,
            model_name=MODEL,
            rows=[row(config, 1.0, trial=trial_id)],
            data=env["data"],
            user_cfg=env["user_cfg"],
            space=env["space"],
            settings=_settings(),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(promote, parents[0], GOOD, "t1")
        second = pool.submit(promote, parents[1], BAD, "t2")
        outcomes = [first.result(), second.result()]

    assert max_active == 1
    assert sum(o.decision == promotion.DECISION_FIRST for o in outcomes) == 1
    assert all(o.decision != promotion.DECISION_NO_BASELINE for o in outcomes)
    alias = client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == max(o.champion_version for o in outcomes)
    assert json.loads(alias.tags["config"]) == GOOD
