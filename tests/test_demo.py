"""Tests for the Bike Sharing demo (task 6.2, specs/demo-snapshots).

Tests that need the real dataset use the demo's local cache when present
(``demo/data/hour.csv``, gitignored) and otherwise download it once; on a
clean checkout with no network they are skipped rather than failing.
"""

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from demo import bike_snapshots as bikes
from demo import demo_config, run_demo


@pytest.fixture(scope="module")
def data_home(tmp_path_factory):
    home = tmp_path_factory.mktemp("bike_data")
    cached = bikes.default_data_home() / bikes.CACHE_NAME
    if cached.exists():
        shutil.copy(cached, home / bikes.CACHE_NAME)
    try:
        bikes.load_snapshot(1, home)  # downloads once if not cached
    except OSError as exc:  # URLError, ConnectionError, timeouts
        pytest.skip(f"Bike Sharing dataset not cached and download failed: {exc}")
    return home


def test_openml_frame_maps_onto_uci_schema():
    """OpenML 42712's labels and raw units map onto UCI's codes and scaling
    (no network: a two-row frame in OpenML's schema)."""
    openml = pd.DataFrame({
        "season": pd.Categorical(["spring", "winter"]),
        "year": [0, 1],
        "month": [1, 12],
        "hour": [0, 23],
        "holiday": pd.Categorical(["False", "True"]),
        "weekday": [6, 0],
        "workingday": pd.Categorical(["False", "True"]),
        "weather": pd.Categorical(["clear", "heavy_rain"]),
        "temp": [9.84, 41.0],
        "feel_temp": [14.395, 50.0],
        "humidity": [0.81, 1.0],
        "windspeed": [0.0, 6.0032],
        "count": [16, 40],
    })
    df = bikes._from_openml_frame(openml)
    assert set(df.columns) == {"cnt", *bikes.FEATURE_COLUMNS}
    assert df["month_index"].tolist() == [1, 24]
    assert df["season"].tolist() == [1.0, 4.0]
    assert df["weathersit"].tolist() == [1.0, 4.0]
    assert df["holiday"].tolist() == [0.0, 1.0]
    assert df["workingday"].tolist() == [0.0, 1.0]
    assert df["temp"].tolist() == [0.24, 1.0]
    assert df["atemp"].tolist() == [0.2879, 1.0]
    assert df["windspeed"].tolist() == [0.0, 0.0896]
    assert df["cnt"].tolist() == [16.0, 40.0]


def test_openml_frame_rejects_unknown_labels():
    openml = pd.DataFrame({
        "season": ["monsoon"], "year": [0], "month": [1], "hour": [0],
        "holiday": ["False"], "weekday": [1], "workingday": ["True"],
        "weather": ["clear"], "temp": [10.0], "feel_temp": [10.0],
        "humidity": [0.5], "windspeed": [0.0], "count": [1],
    })
    with pytest.raises(ValueError, match="season"):
        bikes._from_openml_frame(openml)


def test_snapshot_seven_holds_months_one_to_seven(data_home):
    snap = bikes.load_snapshot(7, data_home)
    assert snap["month_index"].min() == 1
    assert snap["month_index"].max() == 7
    assert set(snap["month_index"].unique()) == set(range(1, 8))
    # roughly 24 rows per day across seven months
    assert 4000 < len(snap) < 6000
    assert set(snap.columns) == {"month_index", "cnt",
                                 *bikes.FEATURE_COLUMNS[:-1]}


def test_snapshot_past_the_end_names_the_largest(data_home):
    largest = bikes.num_snapshots(data_home)
    assert largest == 24
    with pytest.raises(ValueError, match="largest valid snapshot number is 24"):
        bikes.load_snapshot(25, data_home)


def test_sliding_window_keeps_most_recent_months(data_home):
    hook = bikes.make_sliding_window_hook(6)
    snap = bikes.load_snapshot(9, data_home)
    kept = hook(snap)
    assert kept["month_index"].min() == 4
    assert kept["month_index"].max() == 9
    assert len(kept) < len(snap)


def test_sliding_window_applied_before_split(data_home):
    data = demo_config.load_session_data(9, data_home,
                                         sliding_window_months=6)
    # only months 4-9 reach the split: month 9 is test, month 8 validation
    fold = data.cv.test_fold
    snap = bikes.load_snapshot(9, data_home)
    windowed = snap[snap["month_index"] >= 4]
    assert len(data.X_test) == int((windowed["month_index"] == 9).sum())
    assert int((fold == 0).sum()) == int((windowed["month_index"] == 8).sum())
    assert data.cv.get_n_splits() == 1


def test_second_load_works_with_no_network(data_home, monkeypatch):
    first = bikes.load_snapshot(24, data_home)

    def no_network(*args, **kwargs):
        raise ConnectionError("network disabled for test")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    second = bikes.load_snapshot(24, data_home)
    pd.testing.assert_frame_equal(first, second)


def test_demo_split_of_snapshot_six(data_home):
    """Spec scenario: month 6 is the test set, month 5 the validation set,
    months 1-4 the training set."""
    snap = bikes.load_snapshot(6, data_home)
    data = demo_config.load_session_data(6, data_home)
    assert len(data.X_test) == int((snap["month_index"] == 6).sum())
    fold = data.cv.test_fold
    assert int((fold == 0).sum()) == int((snap["month_index"] == 5).sum())
    assert int((fold == -1).sum()) == int((snap["month_index"] <= 4).sum())


def test_demo_config_space_defaults_are_valid(data_home):
    from hpo_template.space import validate_distributions

    validate_distributions(
        demo_config.make_estimator(), demo_config.param_distributions,
        demo_config.param_defaults, mode="fresh",
    )
    data = demo_config.load_session_data(6, data_home)
    assert data.cv.get_n_splits(data.X_fit, data.y_fit) == 1
    assert set(data.X_fit.columns).isdisjoint({demo_config.time_col})


def test_walkthrough_records_four_sessions_in_order(data_home, tmp_path):
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    searches = run_demo.run_walkthrough(
        tracking_uri, data_home,
        fresh_trials=4, warm_trials=4, n_seeds=2, step_budget=20,
    )
    assert [s.mode for s in searches] == ["fresh", "warm", "greedy", "warm"]
    assert [s.mode_run_ for s in searches] == ["fresh", "warm", "greedy", "warm"]
    # chained parents
    assert list(searches[1].parents) == [searches[0].parent_run_id_]
    assert list(searches[3].parents) == [searches[1].parent_run_id_,
                                         searches[2].parent_run_id_]
    # each session was promoted; the first is a first promotion
    from hpo_template import promotion

    assert searches[0]._promotion_outcome.decision == promotion.DECISION_FIRST
    for s in searches[1:]:
        assert s._promotion_outcome.decision in (
            promotion.DECISION_CHALLENGER,
            promotion.DECISION_RETAINED,
            promotion.DECISION_NO_BASELINE,
        )
    # four parent runs recorded, in order
    from hpo_template import tracking

    client = tracking.make_client(tracking_uri)
    exp = client.get_experiment_by_name(demo_config.experiment_name)
    runs = client.search_runs([exp.experiment_id])
    parents = [r for r in runs
               if r.data.tags.get(tracking.PARENT_ROLE_TAG)
               == tracking.PARENT_ROLE_VALUE]
    assert len(parents) == 4
    assert all(r.info.status == "FINISHED" for r in parents)


# --- external targets, flags, namespaces, single sessions -----------------------
# (external-platform-targets tasks 4.1-4.4)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parent_runs(client, experiment_name):
    from hpo_template import tracking

    exp = client.get_experiment_by_name(experiment_name)
    assert exp is not None, f"no experiment {experiment_name}"
    runs = client.search_runs([exp.experiment_id])
    return [r for r in runs
            if r.data.tags.get(tracking.PARENT_ROLE_TAG)
            == tracking.PARENT_ROLE_VALUE]


def test_main_uses_tracking_uri_from_environment(data_home, tmp_path,
                                                 monkeypatch):
    """MLFLOW_TRACKING_URI targets the store; existing runs are kept."""
    from hpo_template import tracking

    uri = f"sqlite:///{tmp_path}/external.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = tracking.make_client(uri)
    pre_exp = client.create_experiment("preexisting")
    pre_run = client.create_run(pre_exp)

    run_demo.main(["--n-trials", "2", "--step-budget", "20",
                   "--max-concurrent-trials", "2", "--cpus-per-trial", "2",
                   "--namespace", "envtest"])

    # the pre-existing run is intact
    assert client.get_run(pre_run.info.run_id).info.experiment_id == pre_exp
    # the walkthrough ran against the same store, in its namespace
    parents = _parent_runs(client, "bike_sharing_envtest")
    assert len(parents) == 4
    # trial flags recorded on the parent runs
    params = parents[0].data.params
    assert params["max_concurrent_trials"] == "2"
    assert params["resources_per_trial"] == '{"cpu":2,"memory":0}'
    # namespaced model registered
    versions = client.search_model_versions(
        "name='bike_sharing_champion_envtest'")
    assert len(versions) == 4


def test_session_without_flags_keeps_defaults(data_home, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    search = run_demo.run_plan_session(
        1, uri, namespace="plain", data_home=data_home, fresh_trials=2,
        step_budget=20,
    )
    params = search._client.get_run(search.parent_run_id_).data.params
    assert params["max_concurrent_trials"] == "4"
    assert params["resources_per_trial"] == '{"cpu":1,"memory":0}'


def test_two_namespaces_on_one_store_are_isolated(data_home, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    from hpo_template import tracking

    a = run_demo.run_plan_session(1, uri, namespace="nsa",
                                  data_home=data_home, fresh_trials=2,
                                  step_budget=20)
    b = run_demo.run_plan_session(1, uri, namespace="nsb",
                                  data_home=data_home, fresh_trials=2,
                                  step_budget=20)
    client = tracking.make_client(uri)
    assert len(_parent_runs(client, "bike_sharing_nsa")) == 1
    assert len(_parent_runs(client, "bike_sharing_nsb")) == 1
    # each namespace has its own champion
    assert a._client.get_model_version_by_alias(
        "bike_sharing_champion_nsa", "champion").version == 1
    assert b._client.get_model_version_by_alias(
        "bike_sharing_champion_nsb", "champion").version == 1
    # sessions of one namespace cannot seed from the other: the experiment
    # that would hold the parents is separate
    assert a.parent_run_id_ != b.parent_run_id_


@pytest.mark.parametrize("namespace", ["a:b", ""])
def test_invalid_namespace_rejected_before_anything_recorded(tmp_path,
                                                             monkeypatch,
                                                             namespace):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    with pytest.raises(SystemExit):
        run_demo.main(["--namespace", namespace])
    assert not (tmp_path / "mlflow.db").exists()


def _run_demo_subprocess(args, uri):
    env = dict(os.environ, MLFLOW_TRACKING_URI=uri)
    return subprocess.run(
        [sys.executable, "demo/run_demo.py", *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900,
    )


def test_walkthrough_as_separate_invocations(data_home, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    for n in (1, 2, 3, 4):
        result = _run_demo_subprocess(
            ["--session", str(n), "--namespace", "steps",
             "--n-trials", "2", "--step-budget", "20"], uri)
        assert result.returncode == 0, result.stderr[-2000:]

    from hpo_template import tracking

    client = tracking.make_client(uri)
    parents = _parent_runs(client, "bike_sharing_steps")
    assert len(parents) == 4
    by_session = {r.data.tags[run_demo.SESSION_TAG]: r for r in parents}
    assert set(by_session) == {"1", "2", "3", "4"}
    assert all(r.data.tags[run_demo.NAMESPACE_TAG] == "steps"
               for r in parents)
    modes = {n: r.data.params["mode"] for n, r in by_session.items()}
    assert modes == {"1": "fresh", "2": "warm", "3": "greedy", "4": "warm"}
    # parent links match the walkthrough
    import json as _json

    def parent_ids(n):
        return _json.loads(by_session[n].data.tags["parent_ids"])

    assert parent_ids("1") == []
    assert parent_ids("2") == [by_session["1"].info.run_id]
    assert parent_ids("3") == [by_session["2"].info.run_id]
    assert parent_ids("4") == [by_session["2"].info.run_id,
                               by_session["3"].info.run_id]
    # one promotion decision each
    for r in parents:
        assert "promotion_decision" in r.data.params
    versions = client.search_model_versions(
        "name='bike_sharing_champion_steps'")
    assert len(versions) == 4


def test_missing_parent_session_fails_before_fitting(data_home, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    result = _run_demo_subprocess(
        ["--session", "2", "--namespace", "gap"], uri)
    assert result.returncode != 0
    assert "session 1" in result.stderr
    assert "missing" in result.stderr
    # nothing was fitted
    from hpo_template import tracking

    client = tracking.make_client(uri)
    exp = client.get_experiment_by_name("bike_sharing_gap")
    assert exp is None or client.search_runs([exp.experiment_id]) == []


def test_duplicated_parent_session_fails_before_fitting(data_home, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    for _ in range(2):
        result = _run_demo_subprocess(
            ["--session", "1", "--namespace", "dup",
             "--n-trials", "2", "--step-budget", "20"], uri)
        assert result.returncode == 0, result.stderr[-2000:]
    result = _run_demo_subprocess(
        ["--session", "2", "--namespace", "dup"], uri)
    assert result.returncode != 0
    assert "session 1" in result.stderr
    assert "duplicated" in result.stderr


@pytest.mark.parametrize("uri, shown", [
    ("https://user:s3cret@mlflow.example:8443/path?x=1",
     "https://user:***@mlflow.example:8443/path?x=1"),
    ("postgresql://mlflow:pw@db/mlflow", "postgresql://mlflow:***@db/mlflow"),
    ("https://user:pw@[::1]:5000/x", "https://user:***@[::1]:5000/x"),
    ("http://u:pw@[fe80::1]/", "http://u:***@[fe80::1]/"),
    ("http://127.0.0.1:5000", "http://127.0.0.1:5000"),
    ("sqlite:////tmp/mlflow.db", "sqlite:////tmp/mlflow.db"),
])
def test_printed_tracking_uri_masks_password(uri, shown):
    assert run_demo.display_uri(uri) == shown
