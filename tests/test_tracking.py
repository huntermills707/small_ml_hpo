"""Tests for tracking.py (tasks 6.1-6.3, specs/experiment-tracking)."""

import json

import pandas as pd
import pytest

from hpo_template import tracking
from hpo_template.config import MetricConfig, SessionSettings, UserConfig
from hpo_template.tuning import TrialRecorder, _with_recorder, run_tuning
from hpo_template.seeds import Candidate
from tests.conftest import good_seed

EXPERIMENT = "test_hpo"


@pytest.fixture()
def tracking_uri(tmp_path) -> str:
    return f"sqlite:///{tmp_path}/mlflow.db"


@pytest.fixture()
def client(tracking_uri):
    c = tracking.make_client(tracking_uri)
    tracking.ensure_experiment(c, EXPERIMENT)
    return c


@pytest.fixture()
def open_kwargs(tiny_user_config, tiny_prepared, tiny_space):
    from hpo_template.data import SplitConfig, prepare_snapshot
    from tests.conftest import make_tiny_frame

    prepared = prepare_snapshot(
        make_tiny_frame(), SplitConfig(val_window=1, test_window=1),
        time_col="month", target_col="y", label="2012-03",
    )
    settings = SessionSettings(
        mode="warm", n=2, m=3, budget=8, parents=["p1", "p2"],
        gamma=0.8, label="2012-03", seed=1,
    )
    return {
        "settings": settings,
        "mode_run": "fresh",
        "fallback_reason": "no usable seeds",
        "parent_ids": ["p1", "p2"],
        "user_cfg": tiny_user_config,
        "prepared": prepared,
        "space": tiny_space,
    }


def _open(client, open_kwargs) -> str:
    exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    run_id = tracking.open_parent(
        client, exp_id,
        settings=open_kwargs["settings"],
        parent_ids=open_kwargs["parent_ids"],
        user_cfg=open_kwargs["user_cfg"],
        space=open_kwargs["space"],
        prepared=open_kwargs["prepared"],
    )
    tracking.log_mode_resolution(
        client, run_id,
        open_kwargs["mode_run"], open_kwargs["fallback_reason"],
    )
    return run_id


# --- 6.1 parent run fields and status ---------------------------------------

def test_parent_run_records_every_field(client, open_kwargs, tiny_space, tiny_prepared):
    run_id = _open(client, open_kwargs)
    run = client.get_run(run_id)
    p = run.data.params
    assert p["requested_mode"] == "warm"
    assert p["mode"] == "fresh"
    assert p["n"] == "2" and p["m"] == "3" and p["budget"] == "8"
    assert p["gamma"] == "0.8"
    assert p["metric_name"] == "rmse"
    assert p["metric_direction"] == "minimize"
    assert p["data_version"] == tiny_prepared.version
    assert p["space_fingerprint"] == tiny_space.fingerprint()
    assert p["data_label"] == "2012-03"

    t = run.data.tags
    assert t["fallback_reason"] == "no usable seeds"
    assert json.loads(t["parent_ids"]) == ["p1", "p2"]
    assert t["pandas_version"] == pd.__version__
    assert json.loads(t["space_definition"]) == tiny_space.to_dicts()
    assert t["feature_schema"] == json.dumps(tiny_prepared.feature_schema)
    assert t["data_label"] == "2012-03"
    assert t[tracking.PARENT_ROLE_TAG] == tracking.PARENT_ROLE_VALUE


def test_parent_run_status_finished_and_failed(client, open_kwargs):
    ok = _open(client, open_kwargs)
    tracking.finish_parent(client, ok)
    assert client.get_run(ok).info.status == "FINISHED"

    bad = _open(client, open_kwargs)
    tracking.fail_parent(client, bad, ValueError("promotion blew up"))
    run = client.get_run(bad)
    assert run.info.status == "FAILED"
    assert "promotion blew up" in run.data.tags["hpo.error"]


def test_open_parent_initialization_error_marks_run_failed(
    client, open_kwargs, monkeypatch
):
    def fail_log_param(*args, **kwargs):
        raise RuntimeError("parameter store failed")

    monkeypatch.setattr(client, "log_param", fail_log_param)
    experiment_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    with pytest.raises(RuntimeError, match="parameter store failed"):
        tracking.open_parent(
            client, experiment_id,
            settings=open_kwargs["settings"],
            parent_ids=open_kwargs["parent_ids"],
            user_cfg=open_kwargs["user_cfg"],
            space=open_kwargs["space"],
        )
    runs = client.search_runs([experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert "parameter store failed" in runs[0].data.tags["hpo.error"]


def test_fail_parent_terminates_when_error_tagging_fails(client, monkeypatch):
    run_id = client.create_run(
        client.get_experiment_by_name(EXPERIMENT).experiment_id
    ).info.run_id

    def fail_set_tag(*args, **kwargs):
        raise RuntimeError("tag store failed")

    monkeypatch.setattr(client, "set_tag", fail_set_tag)
    with pytest.raises(RuntimeError, match="tag store failed"):
        tracking.fail_parent(client, run_id, "original error")
    assert client.get_run(run_id).info.status == "FAILED"


# --- 6.2 child runs and the trials table ------------------------------------

def test_prestart_error_finishes_child_through_full_callback_chain(
    client, tracking_uri
):
    experiment_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    parent_id = client.create_run(experiment_id).info.run_id
    recorder = TrialRecorder()
    run_config = _with_recorder(
        tracking.mlflow_run_config(tracking_uri, EXPERIMENT, parent_id), recorder
    )
    run_config.callbacks[0].setup()

    class FakeTrial:
        trial_id = "prestart"
        config = good_seed()

        def __str__(self):
            return f"trainable_{self.trial_id}"

    trial = FakeTrial()
    for callback in run_config.callbacks:
        callback.on_trial_error(0, [], trial)

    children = tracking.child_runs(client, parent_id)
    assert len(children) == 1
    assert children[0].info.status == "FAILED"
    assert children[0].data.tags["mlflow.parentRunId"] == parent_id
    assert len(recorder.records) == 1
    assert recorder.records[0].outcome(30) == "failed"


def _run_session(client, tracking_uri, tmp_path, tiny_user_config, tiny_prepared):
    exp_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    settings = SessionSettings(mode="greedy", n=2, parents=["p1"])
    run_id = tracking.open_parent(
        client, exp_id,
        settings=settings,
        parent_ids=["p1"],
        user_cfg=tiny_user_config,
        space=tiny_user_config.space,
        prepared=tiny_prepared,
    )
    tracking.log_mode_resolution(client, run_id, "greedy", None)
    seeds = [
        Candidate(config=good_seed(), percentile=1.0, effective_score=1.0,
                  session_id="p1", trial_id="trial-0000", rank=1, age=0),
        Candidate(config=good_seed(lr=0.08, leaves=12), percentile=0.5,
                  effective_score=0.5, session_id="p1", trial_id="trial-0001",
                  rank=2, age=0),
    ]
    _, recorder = run_tuning(
        "greedy", tiny_user_config, tiny_prepared, settings, seeds,
        run_config=tracking.mlflow_run_config(tracking_uri, EXPERIMENT, run_id),
    )
    provenance = tracking.match_seed_provenance(recorder, seeds)
    tracking.tag_child_runs(client, run_id, recorder,
                            num_boost_round=tiny_user_config.num_boost_round,
                            provenance_by_trial=provenance)
    rows = tracking.build_trials_rows(
        recorder, metric_name="rmse", data_version=tiny_prepared.version,
        num_boost_round=tiny_user_config.num_boost_round,
        provenance_by_trial=provenance,
    )
    tracking.log_trials_table(client, run_id, rows)
    tracking.finish_parent(client, run_id)
    return run_id, rows


def test_child_runs_match_trials_table(
    client, tracking_uri, tmp_path, tiny_user_config, tiny_prepared
):
    run_id, rows = _run_session(client, tracking_uri, tmp_path,
                                tiny_user_config, tiny_prepared)

    children = tracking.child_runs(client, run_id)
    assert len(children) == len(rows)

    by_config = {json.dumps(r.config, sort_keys=True): r for r in rows}
    for child in children:
        assert child.data.tags["mlflow.parentRunId"] == run_id
        outcome = child.data.tags["hpo.outcome"]
        metric_history = client.get_metric_history(child.info.run_id, "rmse")
        assert len(metric_history) > 1  # per-round metric history recorded
        # match this child to its table row by LightGBM params
        params = child.data.params
        cfg = {"learning_rate": float(params["learning_rate"]),
               "num_leaves": int(params["num_leaves"]),
               "reg_alpha": float(params["reg_alpha"])}
        row = by_config[json.dumps(cfg, sort_keys=True)]
        assert outcome == row.outcome
        assert row.data_version == tiny_prepared.version
        assert row.ray_trial_id is not None

    # Seed provenance is on the seed rows and on their child runs.
    prov_rows = [r for r in rows if r.provenance]
    assert len(prov_rows) == 2
    assert prov_rows[0].provenance["parent_session_id"] == "p1"
    seed_children = [c for c in children
                     if "hpo.seed.parent_session_id" in c.data.tags]
    assert len(seed_children) == 2
    for child in seed_children:
        assert child.data.tags["hpo.seed.parent_session_id"] == "p1"
        assert "hpo.seed.percentile" in child.data.tags
        assert "hpo.seed.effective_score" in child.data.tags


def test_match_seed_provenance_consumed_once():
    """A later trial re-proposing a seed's config is NOT labelled a seed."""
    from hpo_template.seeds import Candidate
    from hpo_template.tuning import TrialRecord

    cfg = {"learning_rate": 0.05, "num_leaves": 8, "reg_alpha": 1e-3}
    seed = Candidate(config=cfg, percentile=1.0, effective_score=1.0,
                     session_id="p1", trial_id="trial-0007", rank=1, age=0)
    recorder = tracking.TrialRecorder.__new__(tracking.TrialRecorder)
    seed_trial = TrialRecord(trial_id="aaa000", number=0, config=dict(cfg))
    dup_trial = TrialRecord(trial_id="bbb111", number=1, config=dict(cfg))
    recorder.records = [seed_trial, dup_trial]

    by_trial = tracking.match_seed_provenance(recorder, [seed])
    assert list(by_trial) == ["aaa000"]
    assert by_trial["aaa000"]["source_trial"] == "trial-0007"


def test_trials_table_round_trips_through_load(
    client, tracking_uri, tmp_path, tiny_user_config, tiny_prepared
):
    run_id, rows = _run_session(client, tracking_uri, tmp_path,
                                tiny_user_config, tiny_prepared)
    loaded = tracking.load_parent_session(client, run_id)
    assert loaded.meta.session_id == run_id
    assert loaded.meta.direction == "minimize"
    assert loaded.space.fingerprint() == tiny_user_config.space.fingerprint()
    assert len(loaded.rows) == len(rows)
    for got, want in zip(loaded.rows, rows):
        assert got.config == want.config
        assert got.outcome == want.outcome
        assert got.metric == pytest.approx(want.metric)
        assert got.ray_trial_id == want.ray_trial_id


# --- 6.3 loading parent sessions: rejections --------------------------------

def test_unknown_parent_id_rejected(client):
    with pytest.raises(ValueError, match="no-such-id"):
        tracking.load_parent_session(client, "no-such-id")


def test_failed_parent_rejected_with_status(client, open_kwargs):
    run_id = _open(client, open_kwargs)
    tracking.fail_parent(client, run_id, "boom")
    with pytest.raises(ValueError) as exc:
        tracking.load_parent_session(client, run_id)
    assert run_id in str(exc.value)
    assert "FAILED" in str(exc.value)


def test_parent_without_trials_table_rejected(client, open_kwargs):
    run_id = _open(client, open_kwargs)
    tracking.finish_parent(client, run_id)
    with pytest.raises(ValueError) as exc:
        tracking.load_parent_session(client, run_id)
    assert run_id in str(exc.value)
    assert "trials table" in str(exc.value)
