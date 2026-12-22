"""Tests for tracking.py (task 5.1, specs/experiment-tracking)."""

import json

import numpy as np
import pytest
from lightgbm import LGBMRegressor
from sklearn.metrics import get_scorer, make_scorer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template import tracking
from tests.conftest import make_tiny_frame
from tests.test_search import (
    DISTS,
    make_data,
    make_holdout_search,
    make_search,
)


@pytest.fixture()
def tracking_uri(tmp_path) -> str:
    return f"sqlite:///{tmp_path}/mlflow.db"


@pytest.fixture()
def client(tracking_uri):
    return tracking.make_client(tracking_uri)


# --- parent run fields and status -----------------------------------------------

@pytest.mark.slow
def test_parent_run_records_every_field(tmp_path, monkeypatch):
    monkeypatch.delenv("RAY_STORAGE", raising=False)
    X, y = make_data()
    s = make_search(tmp_path, mode="fresh", data_label="2012-03",
                    n_trials=4).fit(X, y)
    run = s._client.get_run(s.parent_run_id_)
    p = run.data.params
    assert p["requested_mode"] == "fresh"
    assert p["mode"] == "fresh"
    assert p["n_seeds"] == "1" and p["n_startup_trials"] == "0"
    assert p["n_trials"] == "4"
    assert p["gamma"] == "0.8"
    assert p["protocol"] == "cv"
    assert p["enable_pruning"] == "False"
    # a CV session records no ASHA settings
    assert "max_iter" not in p
    assert "grace_period" not in p
    assert "reduction_factor" not in p
    assert p["direction"] == "maximize"
    assert json.loads(p["scorer"]) == {
        "kind": "named", "name": "neg_root_mean_squared_error"
    }
    assert p["cv"].endswith("KFold")
    assert len(p["cv_folds_digest"]) == 64
    assert p["n_splits"] == "3"
    assert int(p["refit_random_state"]) >= 0
    assert p["data_version"] == s.data_version_
    assert p["data_label"] == "2012-03"
    assert len(p["space_fingerprint"]) == 64
    # the digest is of the folds the session materialized (cv=3: KFold)
    assert p["cv_folds_digest"] == tracking.folds_digest(
        list(KFold(n_splits=3).split(X, y)))
    assert p["max_concurrent_trials"] == "2"  # make_search default
    assert json.loads(p["resources_per_trial"]) == {
        "cpu": 1, "memory": 0, "gpu": 0}
    assert p["ray_address"]
    assert p["artifact_location"].startswith("file://")
    assert p["storage_path"] == tracking.resolve_storage_path(None)

    t = run.data.tags
    assert json.loads(t["parent_ids"]) == []
    assert json.loads(t["estimator_identity"])[-1][0] == "model"
    assert t["data_label"] == "2012-03"
    assert t["pandas_version"]
    assert json.loads(t["space_definition"])["distributions"].keys() == \
        DISTS.keys()
    assert json.loads(t["feature_schema"]) == {"x1": "float64", "x2": "float64"}
    assert t[tracking.PARENT_ROLE_TAG] == tracking.PARENT_ROLE_VALUE


def test_parent_run_status_finished_and_failed(client):
    exp_id = tracking.ensure_experiment(client, "status_test")
    info = _minimal_info()
    ok = tracking.open_parent(client, exp_id, info)
    tracking.finish_parent(client, ok)
    assert client.get_run(ok).info.status == "FINISHED"

    bad = tracking.open_parent(client, exp_id, info)
    tracking.fail_parent(client, bad, ValueError("promotion blew up"))
    run = client.get_run(bad)
    assert run.info.status == "FAILED"
    assert "promotion blew up" in run.data.tags["hpo.error"]


def _minimal_info() -> "tracking.ParentRunInfo":
    return tracking.ParentRunInfo(
        requested_mode="fresh", n_seeds=1, n_startup_trials=0, n_trials=4,
        gamma=0.8, protocol="cv", enable_pruning=False, max_iter=None,
        grace_period=None, reduction_factor=None, parent_ids=[],
        space_definition="{}", space_fingerprint="fp",
        estimator_identity="id", scorer_description="{}",
        scorer_complete=True, cv_description="KFold",
        cv_folds_digest="fd", n_splits=3, refit_random_state=1,
        data_version="v",
    )


@pytest.mark.usefixtures("in_process_tuning")
@pytest.mark.parametrize("n_folds", [3, 5])
def test_cv_session_records_protocol_without_asha_params(tmp_path, n_folds):
    """experiment-tracking delta: cross-validation sessions record protocol
    cv, pruning disabled, and no step budget or pruning schedule."""
    X, y = make_data()
    s = make_search(tmp_path, cv=n_folds).fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["protocol"] == "cv"
    assert p["enable_pruning"] == "False"
    assert p["n_splits"] == str(n_folds)
    assert "max_iter" not in p
    assert "grace_period" not in p
    assert "reduction_factor" not in p
    assert p["cv"].endswith("KFold")  # the shared splitter key


@pytest.mark.usefixtures("in_process_tuning")
def test_holdout_session_records_protocol_and_asha_params(tmp_path):
    """experiment-tracking delta: a holdout session records protocol
    holdout, one split, the fraction in the splitter description, and the
    ASHA settings."""
    X, y = make_data()
    s = make_holdout_search(tmp_path, validation=0.2, max_iter=200).fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["protocol"] == "holdout"
    assert p["enable_pruning"] == "True"
    assert p["n_splits"] == "1"
    assert "0.2" in p["cv"]
    assert p["cv"].startswith("holdout(fraction=")
    assert p["max_iter"] == "200"
    assert p["grace_period"] == "5"
    assert p["reduction_factor"] == "2"


@pytest.mark.usefixtures("in_process_tuning")
def test_holdout_session_with_pruning_disabled_still_records_asha(tmp_path):
    """experiment-tracking delta: holdout with pruning disabled records the
    step budget and pruning schedule anyway."""
    X, y = make_data()
    s = make_holdout_search(tmp_path, enable_pruning=False).fit(X, y)
    p = s._client.get_run(s.parent_run_id_).data.params
    assert p["protocol"] == "holdout"
    assert p["enable_pruning"] == "False"
    assert p["max_iter"] == "15"
    assert p["grace_period"] == "5"
    assert p["reduction_factor"] == "2"


def test_open_parent_initialization_error_marks_run_failed(client, monkeypatch):
    def fail_log_param(*args, **kwargs):
        raise RuntimeError("parameter store failed")

    monkeypatch.setattr(client, "log_param", fail_log_param)
    experiment_id = tracking.ensure_experiment(client, "init_fail")
    with pytest.raises(RuntimeError, match="parameter store failed"):
        tracking.open_parent(client, experiment_id, _minimal_info())
    runs = client.search_runs([experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert "parameter store failed" in runs[0].data.tags["hpo.error"]


def test_fail_parent_terminates_when_error_tagging_fails(client, monkeypatch):
    run_id = client.create_run(
        tracking.ensure_experiment(client, "tag_fail")
    ).info.run_id

    def fail_set_tag(*args, **kwargs):
        raise RuntimeError("tag store failed")

    monkeypatch.setattr(client, "set_tag", fail_set_tag)
    with pytest.raises(RuntimeError, match="tag store failed"):
        tracking.fail_parent(client, run_id, "original error")
    assert client.get_run(run_id).info.status == "FAILED"


# --- child runs and the trials table ----------------------------------------------

@pytest.mark.slow
def test_child_runs_and_trials_table_describe_the_session(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, n_trials=2).fit(X, y)
    client = s._client
    children = tracking.child_runs(client, s.parent_run_id_)
    assert len(children) == s.n_trials_ == 2
    node_ids = set()
    for child in children:
        assert child.data.tags["mlflow.parentRunId"] == s.parent_run_id_
        assert child.data.tags["hpo.outcome"] in (
            "completed", "pruned", "failed"
        )
        # single-fit trials: per-fold scores in the metric history
        history = client.get_metric_history(child.info.run_id, "score")
        assert len(history) >= 1
        node_id = child.data.tags["hpo.node_id"]
        assert node_id != "unknown"
        node_ids.add(node_id)
        assert child.data.tags["hpo.node_ip"]
    assert len(node_ids) == 1  # a local session runs on one node

    # the table round-trips through load and matches the fitted search
    loaded = tracking.load_parent_session(client, s.parent_run_id_)
    assert loaded.meta.session_id == s.parent_run_id_
    assert loaded.meta.direction == "maximize"
    assert loaded.space_fingerprint == client.get_run(
        s.parent_run_id_).data.params["space_fingerprint"]
    assert len(loaded.rows) == s.n_trials_
    for got, want in zip(loaded.rows, s._rows):
        assert got.config == want.config
        assert got.outcome == want.outcome
        assert got.metric == pytest.approx(want.metric)
        assert got.ray_trial_id == want.ray_trial_id
    for row, outcome in zip(loaded.rows, s.cv_results_["outcome"]):
        assert row.outcome == outcome
        assert row.data_version == s.data_version_


@pytest.mark.slow
def test_stepwise_child_runs_record_per_step_history(tmp_path):
    X, y = make_data()
    n = len(X)
    split = np.full(n, -1)
    split[int(n * 0.75):] = 0
    from sklearn.model_selection import PredefinedSplit

    s = make_holdout_search(tmp_path, n_trials=4, max_iter=12, grace_period=6,
                            validation=PredefinedSplit(split)).fit(X, y)
    client = s._client
    children = tracking.child_runs(client, s.parent_run_id_)
    completed = [c for c in children
                 if c.data.tags.get("hpo.outcome") == "completed"]
    assert completed
    for child in completed:
        history = client.get_metric_history(child.info.run_id, "score")
        assert len(history) > 1  # per-step history
        assert int(child.data.tags["hpo.training_length"]) == 12


def test_match_seed_provenance_consumed_once():
    from hpo_template.seeds import Candidate
    from hpo_template.tuning import TrialRecord, TrialRecorder

    cfg = {"model__learning_rate": 0.05}
    seed = Candidate(config=cfg, percentile=1.0, effective_score=1.0,
                     session_id="p1", trial_id="trial-0007", rank=1, age=0)
    recorder = TrialRecorder.__new__(TrialRecorder)
    seed_trial = TrialRecord(trial_id="aaa000", number=0, config=dict(cfg))
    dup_trial = TrialRecord(trial_id="bbb111", number=1, config=dict(cfg))
    recorder.records = [seed_trial, dup_trial]

    by_trial = tracking.match_seed_provenance(recorder, [seed])
    assert list(by_trial) == ["aaa000"]
    assert by_trial["aaa000"]["source_trial"] == "trial-0007"


# --- parents across protocols (experiment-tracking delta) --------------------------

@pytest.mark.slow
def test_warm_holdout_seeded_from_cv_parent(tmp_path):
    X, y = make_data()
    parent = make_search(tmp_path, n_trials=4).fit(X, y)
    child = make_holdout_search(
        tmp_path, mode="warm", parents=[parent.parent_run_id_],
        n_seeds=2, n_startup_trials=1, n_trials=3,
        max_concurrent_trials=1).fit(X, y)
    assert child.mode_run_ == "warm"
    sources = child.cv_results_["seed_source"]
    assert all(sources[:2]) and not any(sources[2:])
    parent_configs = {r.trial_id: r.config for r in parent._rows}
    for provenance, config in zip(sources[:2],
                                  child.cv_results_["params"][:2]):
        assert provenance["parent_session_id"] == parent.parent_run_id_
        assert config == parent_configs[provenance["source_trial"]]
    run = child._client.get_run(child.parent_run_id_)
    assert run.data.params["protocol"] == "holdout"


@pytest.mark.slow
def test_warm_cv_seeded_from_pruned_holdout_parent(tmp_path):
    X, y = make_data()
    parent = make_holdout_search(
        tmp_path, n_trials=10, n_startup_trials=6, max_iter=30,
        grace_period=5, reduction_factor=2,
        # sequential trials, so ASHA's decisions don't depend on the
        # order concurrent trials reach each rung
        max_concurrent_trials=1).fit(X, y)
    outcomes = [r.outcome for r in parent._rows]
    assert "pruned" in outcomes  # a genuinely pruned parent session
    child = make_search(
        tmp_path, mode="warm", parents=[parent.parent_run_id_],
        n_seeds=2, n_startup_trials=1, n_trials=3,
        max_concurrent_trials=1).fit(X, y)
    assert child.mode_run_ == "warm"
    sources = child.cv_results_["seed_source"]
    assert all(sources[:2]) and not any(sources[2:])
    completed = {r.trial_id: r.config for r in parent._rows
                 if r.outcome == "completed"}
    for provenance, config in zip(sources[:2],
                                  child.cv_results_["params"][:2]):
        assert provenance["parent_session_id"] == parent.parent_run_id_
        assert provenance["source_trial"] in completed
        assert config == completed[provenance["source_trial"]]
    run = child._client.get_run(child.parent_run_id_)
    assert run.data.params["protocol"] == "cv"


@pytest.mark.slow
def test_greedy_cv_retrains_holdout_parents_best_configs_unpruned(tmp_path):
    X, y = make_data()
    parent = make_holdout_search(tmp_path, n_trials=4).fit(X, y)
    child = make_search(tmp_path, mode="greedy",
                        parents=[parent.parent_run_id_],
                        n_seeds=2).fit(X, y)
    assert child.mode_run_ == "greedy"
    assert child.n_trials_ == 2
    assert all(o == "completed" for o in child.cv_results_["outcome"])
    parent_configs = {json.dumps(r.config, sort_keys=True)
                      for r in parent._rows if r.outcome == "completed"}
    for config in child.cv_results_["params"]:
        assert json.dumps(config, sort_keys=True) in parent_configs


# --- loading parent sessions: rejections ---------------------------------------------

def test_unknown_parent_id_rejected(client):
    with pytest.raises(ValueError, match="no-such-id"):
        tracking.load_parent_session(client, "no-such-id")


@pytest.mark.slow
def test_failed_parent_rejected_with_status(tmp_path):
    X, y = make_data()
    search = make_search(
        tmp_path,
        estimator=Pipeline([("model", _AlwaysFails())]),
        param_distributions={"model__fail": __import__("optuna").distributions
                             .CategoricalDistribution([True])},
        n_trials=1,
    )
    with pytest.raises(ValueError, match="no trial completed"):
        search.fit(X, y)
    failed = [r for r in _all_runs(search) if r.info.status == "FAILED"]
    with pytest.raises(ValueError, match="FAILED"):
        tracking.load_parent_session(tracking.make_client(search.tracking_uri), failed[0].info.run_id)


def _all_runs(search):
    client = tracking.make_client(search.tracking_uri)
    exp = client.get_experiment_by_name(search.experiment_name)
    return client.search_runs([exp.experiment_id])


class _AlwaysFails:
    def __init__(self, fail: bool = True):
        self.fail = fail

    def get_params(self, deep=True):
        return {"fail": self.fail}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X, y):
        raise RuntimeError("boom")


def test_parent_without_trials_table_rejected(client):
    exp_id = tracking.ensure_experiment(client, "no_table")
    run_id = tracking.open_parent(client, exp_id, _minimal_info())
    tracking.finish_parent(client, run_id)
    with pytest.raises(ValueError, match="trials table"):
        tracking.load_parent_session(client, run_id)


# --- concurrency, resources and placement recording (trial-resources spec) -------

@pytest.mark.slow
def test_parent_run_records_concurrency_resources_and_address(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, max_concurrent_trials=2,
                    resources_per_trial={"cpu": 1, "memory": "1GiB"}).fit(X, y)
    run = s._client.get_run(s.parent_run_id_)
    p = run.data.params
    assert p["max_concurrent_trials"] == "2"
    assert json.loads(p["resources_per_trial"]) == {
        "cpu": 1, "memory": 2**30, "gpu": 0}
    import ray

    assert p["ray_address"] == ray.get_runtime_context().gcs_address


class _SetParamsFailsRegressor:
    def __init__(self, boom: int = 0):
        self.boom = boom

    def get_params(self, deep=True):
        return {"boom": self.boom}

    def set_params(self, **params):
        raise ValueError("set_params exploded")

    def fit(self, X, y):
        return self


@pytest.mark.slow
def test_trial_failing_before_first_report_records_unknown_node(tmp_path):
    X, y = make_data()
    search = make_search(
        tmp_path,
        estimator=Pipeline([("model", _SetParamsFailsRegressor())]),
        param_distributions={"model__boom": __import__("optuna").distributions
                             .CategoricalDistribution([1])},
        n_trials=1,
    )
    with pytest.raises(ValueError, match="no trial completed"):
        search.fit(X, y)
    client = tracking.make_client(search.tracking_uri)
    failed = [
        r for r in _all_runs(search)
        if r.info.status == "FAILED"
        and r.data.tags.get(tracking.PARENT_ROLE_TAG) == tracking.PARENT_ROLE_VALUE
    ]
    assert len(failed) == 1
    children = tracking.child_runs(client, failed[0].info.run_id)
    assert children
    assert all(c.data.tags["hpo.node_id"] == "unknown" for c in children)


# --- CV and scorer provenance ---------------------------------------------------------

def test_unseeded_shuffled_kfold_gives_different_fold_digests():
    X, y = make_data()
    cv = KFold(n_splits=3, shuffle=True)
    assert tracking.folds_digest(list(cv.split(X, y))) != \
        tracking.folds_digest(list(cv.split(X, y)))


def test_seeded_shuffled_kfold_gives_same_fold_digest():
    X, y = make_data()
    digests = {
        tracking.folds_digest(list(
            KFold(n_splits=3, shuffle=True, random_state=5).split(X, y)))
        for _ in range(2)
    }
    assert len(digests) == 1


def test_two_anonymous_scorers_have_different_descriptions():
    def make_loss(multiplier):
        def loss(y_true, y_pred):
            return multiplier * float(np.mean((y_true - y_pred) ** 2))

        return make_scorer(loss, greater_is_better=False)

    d1, c1 = tracking.describe_scorer(make_loss(1.0))
    d2, c2 = tracking.describe_scorer(make_loss(1.0))
    assert c1 and c2
    assert d1 == d2  # equivalent closures: same description

    d3, _ = tracking.describe_scorer(make_loss(2.0))
    assert d1 != d3  # different captured values: different descriptions

    other = make_scorer(lambda y_true, y_pred: 0.0, greater_is_better=False)
    d4, _ = tracking.describe_scorer(other)
    assert d4 != d1  # different anonymous functions


def test_named_and_estimator_scorers_describe_simply():
    d, complete = tracking.describe_scorer("neg_root_mean_squared_error")
    assert complete
    assert json.loads(d) == {"kind": "named", "name": "neg_root_mean_squared_error"}
    d, complete = tracking.describe_scorer(None)
    assert complete
    assert json.loads(d) == {"kind": "estimator_score"}
    d, complete = tracking.describe_scorer(get_scorer("roc_auc"))
    assert complete
    parsed = json.loads(d)
    assert parsed["kind"] == "scorer"
    assert parsed["response_method"]


@pytest.mark.slow
def test_unserializable_scorer_config_marks_incomplete(tmp_path):
    X, y = make_data()

    def loss(y_true, y_pred, transform=None):
        values = (y_true - y_pred) ** 2
        if transform is not None:
            values = transform(values)
        return float(np.mean(values))

    scorer = make_scorer(loss, greater_is_better=False,
                         transform=lambda v: v)  # a lambda kwarg
    description, complete = tracking.describe_scorer(scorer)
    assert not complete
    assert "unserializable" in description

    # The session runs normally and is tagged incomplete.
    s = make_search(tmp_path, scoring=scorer).fit(X, y)
    run = s._client.get_run(s.parent_run_id_)
    assert run.info.status == "FINISHED"
    assert run.data.tags["scorer_description_complete"] == "false"


def test_equivalent_scorer_instances_describe_identically():
    a = make_scorer(lambda yt, yp: 0.0, greater_is_better=False)
    b = make_scorer(lambda yt, yp: 0.0, greater_is_better=False)
    da, _ = tracking.describe_scorer(a)
    db, _ = tracking.describe_scorer(b)
    assert da == db


def test_partial_scorer_describes_function_args_and_keywords():
    import functools

    def loss(y_true, y_pred, scale=1.0):
        return scale * float(np.mean((y_true - y_pred) ** 2))

    scorer = make_scorer(functools.partial(loss, scale=2.0),
                         greater_is_better=False)
    description, complete = tracking.describe_scorer(scorer)
    assert complete
    parsed = json.loads(description)
    assert parsed["score_func"]["kind"] == "partial"
    assert parsed["score_func"]["keywords"] == {"scale": 2.0}


def test_legacy_trials_table_with_best_iteration_loads(client, tmp_path):
    """Trials tables written before this API used the best_iteration key."""
    exp_id = tracking.ensure_experiment(client, "legacy_table")
    run_id = client.create_run(exp_id).info.run_id
    row = {
        "trial_id": "trial-0000", "config": {"a": 1}, "metric": 1.0,
        "training_length": 10, "outcome": "completed", "data_version": "v",
        "provenance": None, "best_iteration": 7, "ray_trial_id": "x",
    }
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps(row) + "\n")
    client.log_artifact(run_id, str(path))
    tracking.finish_parent(client, run_id)
    loaded = tracking.load_parent_session(client, run_id)
    assert loaded.rows[0].best_step == 7


def test_oversized_scorer_description_is_bounded_and_incomplete():
    def loss(y_true, y_pred, note=None):
        return 0.0

    scorer = make_scorer(loss, greater_is_better=False, note="x" * 9000)
    text, complete = tracking.describe_scorer(scorer)
    assert not complete
    assert len(text) <= tracking.MAX_SCORER_DESCRIPTION_CHARS
    assert json.loads(text)["kind"] == "oversized"


def test_unjsonable_scorer_kwarg_marks_incomplete_without_raising():
    from decimal import Decimal

    def loss(y_true, y_pred, weights=None):
        return 0.0

    scorer = make_scorer(loss, greater_is_better=False,
                         weights=np.array([Decimal("1.5")], dtype=object))
    text, complete = tracking.describe_scorer(scorer)
    assert not complete
    json.loads(text)  # still valid JSON


# --- artifact location of an existing experiment (task 2.4) ----------------------

def test_ensure_experiment_same_location_relative_path_and_file_uri(
    client, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    exp_id = tracking.ensure_experiment(client, "loc_exp", "artifacts")
    again = tracking.ensure_experiment(
        client, "loc_exp", (tmp_path / "artifacts").as_uri()
    )
    assert again == exp_id


def test_ensure_experiment_mismatched_location_rejected(client, tmp_path):
    tracking.ensure_experiment(client, "loc_exp", str(tmp_path / "a"))
    with pytest.raises(ValueError, match="experiment_name") as exc:
        tracking.ensure_experiment(client, "loc_exp", str(tmp_path / "b"))
    message = str(exc.value)
    assert str(tmp_path / "a") in message  # names both locations
    assert str(tmp_path / "b") in message
    # Nothing was recorded: no parent run exists.
    exp = client.get_experiment_by_name("loc_exp")
    assert client.search_runs([exp.experiment_id]) == []


def test_ensure_experiment_none_accepts_any_existing_location(client, tmp_path):
    exp_id = tracking.ensure_experiment(client, "loc_exp", str(tmp_path / "a"))
    assert tracking.ensure_experiment(client, "loc_exp") == exp_id


def test_ensure_experiment_converts_plain_local_path_to_file_uri(
    client, tmp_path, monkeypatch
):
    # A plain POSIX path whose first segment collides with an MLflow scheme
    # prefix ("runs:") must not reach MLflow verbatim.
    monkeypatch.chdir(tmp_path)
    exp_id = tracking.ensure_experiment(client, "runs_prefix", "runs:v1/x")
    location = client.get_experiment_by_name("runs_prefix").artifact_location
    assert location.startswith("file://")
    # the same plain path still matches the created experiment
    assert tracking.ensure_experiment(client, "runs_prefix", "runs:v1/x") == \
        exp_id


# --- concurrent creation of a new experiment (external-platform-targets 2.1) ----

def test_concurrent_creation_shares_one_experiment(client, monkeypatch):
    """Two sessions starting on the same new experiment both get its ID."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    real_get = client.get_experiment_by_name
    barrier = threading.Barrier(2)
    calls = threading.local()

    def racing_get(name):
        # Hold both threads at their first lookup so both see "no
        # experiment" and race into create_experiment.
        if not getattr(calls, "seen", False):
            calls.seen = True
            barrier.wait(timeout=10)
            return None
        return real_get(name)

    monkeypatch.setattr(client, "get_experiment_by_name", racing_get)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(
            lambda _: tracking.ensure_experiment(client, "raced_exp"),
            range(2),
        ))
    assert ids[0] == ids[1]
    assert real_get("raced_exp").experiment_id == ids[0]


def test_racing_creation_with_different_location_fails(client, tmp_path,
                                                       monkeypatch):
    """The loser of a creation race still gets the two-locations error."""
    tracking.ensure_experiment(client, "raced_exp", str(tmp_path / "a"))
    real_get = client.get_experiment_by_name

    def get_then_real(name):
        # first call (the pre-check) sees nothing; the re-fetch after
        # RESOURCE_ALREADY_EXISTS sees the winner
        get_then_real.calls += 1
        return None if get_then_real.calls == 1 else real_get(name)

    get_then_real.calls = 0
    monkeypatch.setattr(client, "get_experiment_by_name", get_then_real)
    with pytest.raises(ValueError, match="experiment_name") as exc:
        tracking.ensure_experiment(client, "raced_exp", str(tmp_path / "b"))
    assert str(tmp_path / "a") in str(exc.value)
    assert str(tmp_path / "b") in str(exc.value)
