"""Tests for the Bike Sharing demo (task 6.2, specs/demo-snapshots).

Tests that need the real dataset use the demo's local cache when present
(``demo/data/hour.csv``, gitignored) and otherwise download it once; on a
clean checkout with no network they are skipped rather than failing.
"""

import shutil
import urllib.request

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
