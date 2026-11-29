"""Tests for the Bike Sharing demo (tasks 9.1-9.2, specs/demo-snapshots).

Tests that need the real dataset use the demo's local cache when present
(``demo/data/hour.csv``, gitignored) and otherwise download it once; on a
clean checkout with no network they are skipped rather than failing.
"""

import shutil
import urllib.request

import pandas as pd
import pytest

from demo import bike_snapshots as bikes
from demo import demo_config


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
    from hpo_template.data import prepare_snapshot

    cfg = demo_config.build_user_config(6, data_home)
    prepared = prepare_snapshot(cfg.loader(), cfg.split, cfg.time_col,
                                cfg.target_col)
    assert set(prepared.test["month_index"]) == {6}
    assert set(prepared.val["month_index"]) == {5}
    assert set(prepared.train["month_index"]) == {1, 2, 3, 4}


def test_demo_config_builds_a_valid_user_config(data_home):
    cfg = demo_config.build_user_config(6, data_home)
    assert cfg.metric.name == "rmse"
    assert cfg.metric.direction == "minimize"
    assert cfg.time_col == "month_index"
    assert cfg.target_col == "cnt"
    assert cfg.num_boost_round > 0
    # defaults in the demo space must be valid
    for p in cfg.space:
        p.__post_init__()  # re-validates bounds/choices/defaults
    snap = cfg.loader()
    assert {"month_index", "cnt"}.issubset(snap.columns)
