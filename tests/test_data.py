"""Tests for data.py and split.py (task 1.2, specs/data-versioning)."""

import numpy as np
import pandas as pd
import pytest

from hpo_template import tracking
from hpo_template.data import data_digest, feature_schema, log_dataset_input
from hpo_template.split import temporal_split
from tests.conftest import make_tiny_xy


def month_frame(n_months: int = 9) -> pd.DataFrame:
    rows = []
    for m in range(1, n_months + 1):
        for h in range(4):
            rows.append({"month": m, "hour": h, "temp": float(m) + h / 10.0,
                         "cnt": 100 * m + h})
    return pd.DataFrame(rows)


def xy(df: pd.DataFrame):
    return df[["month", "hour", "temp"]], df["cnt"]


# --- data digest -------------------------------------------------------------

def test_same_inputs_same_digest():
    X, y = xy(month_frame())
    assert data_digest(X, y) == data_digest(X.copy(), y.copy())


def test_single_changed_value_new_digest():
    X, y = xy(month_frame())
    changed = X.copy()
    changed.loc[0, "temp"] += 5.0
    assert data_digest(X, y) != data_digest(changed, y)
    changed_y = y.copy()
    changed_y.iloc[0] += 1
    assert data_digest(X, y) != data_digest(X, changed_y)


def test_reordered_rows_new_digest():
    X, y = xy(month_frame())
    shuffled = X.sample(frac=1.0, random_state=7)
    assert data_digest(X, y) != data_digest(shuffled, y.loc[shuffled.index])


def test_change_past_row_ten_thousand_new_digest():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=20_000), "b": rng.normal(size=20_000)})
    y = pd.Series(rng.normal(size=20_000), name="y")
    changed = X.copy()
    changed.iloc[15_000, 0] += 1.0
    assert data_digest(X, y) != data_digest(changed, y)


def test_column_names_and_dtypes_count():
    X, y = xy(month_frame())
    renamed = X.rename(columns={"temp": "temperature"})
    assert data_digest(X, y) != data_digest(renamed, y)
    recast = X.astype({"hour": "float64"})
    assert data_digest(X, y) != data_digest(recast, y)


def test_groups_are_part_of_the_digest():
    X, y = xy(month_frame())
    groups = np.arange(len(X)) % 3
    assert data_digest(X, y) != data_digest(X, y, groups)
    assert data_digest(X, y, groups) != data_digest(X, y, groups[::-1].copy())


def test_array_inputs_digest():
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6, dtype=float)
    assert data_digest(X, y) == data_digest(X.copy(), y.copy())
    assert data_digest(X, y) != data_digest(X[::-1].copy(), y)


def test_feature_schema_from_table_only():
    X, _ = xy(month_frame())
    schema = feature_schema(X)
    assert schema == {"month": "int64", "hour": "int64", "temp": "float64"}
    assert feature_schema(np.zeros((3, 2))) == {}


# --- MLflow dataset logging ----------------------------------------------------

@pytest.fixture()
def client(tmp_path):
    return tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")


def _run_with_datasets(client):
    exp_id = tracking.ensure_experiment(client, "data_test")
    run_id = client.create_run(exp_id).info.run_id
    X, y = xy(month_frame())
    train_digest = log_dataset_input(
        client, run_id, X, y, name="training", context="training"
    )
    X_test, y_test = xy(month_frame(2))
    test_digest = log_dataset_input(
        client, run_id, X_test, y_test, name="test", context="test"
    )
    return run_id, train_digest, test_digest


def test_datasets_read_back_from_run(client):
    run_id, train_digest, test_digest = _run_with_datasets(client)
    run = client.get_run(run_id)
    inputs = run.inputs.dataset_inputs
    assert len(inputs) == 2
    by_name = {di.dataset.name: di for di in inputs}
    assert set(by_name) == {"training", "test"}
    assert by_name["training"].dataset.digest == train_digest[:36]
    assert by_name["test"].dataset.digest == test_digest[:36]
    assert {t.key: t.value for t in by_name["training"].tags}["context"] == "training"
    assert {t.key: t.value for t in by_name["test"].tags}["context"] == "test"


def test_dataset_digest_covers_all_rows(client):
    exp_id = tracking.ensure_experiment(client, "data_test")
    run_id = client.create_run(exp_id).info.run_id
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=20_000)})
    y = pd.Series(rng.normal(size=20_000), name="y")
    first = log_dataset_input(client, run_id, X, y, name="training",
                              context="training")
    changed = X.copy()
    changed.iloc[19_999, 0] += 1.0
    second = log_dataset_input(client, run_id, changed, y, name="training2",
                               context="training")
    assert first != second


def test_numpy_dataset_logged(client):
    exp_id = tracking.ensure_experiment(client, "data_test")
    run_id = client.create_run(exp_id).info.run_id
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6, dtype=float)
    digest = log_dataset_input(client, run_id, X, y, name="training",
                               context="training")
    run = client.get_run(run_id)
    assert run.inputs.dataset_inputs[0].dataset.digest == digest[:36]


# --- temporal split ------------------------------------------------------------

def test_temporal_split_months_one_to_nine():
    df = month_frame(9)
    earlier, recent = temporal_split(df, "month", 1)
    assert set(recent["month"]) == {9}
    assert set(earlier["month"]) == set(range(1, 9))
    earlier2, recent2 = temporal_split(earlier, "month", 1)
    assert set(recent2["month"]) == {8}
    assert set(earlier2["month"]) == set(range(1, 8))


def test_temporal_split_datetime_offset():
    dates = pd.date_range("2021-01-01", periods=90, freq="D")
    df = pd.DataFrame({"ts": dates, "y": np.arange(90, dtype=float)})
    earlier, recent = temporal_split(df, "ts", pd.DateOffset(days=10))
    assert len(recent) == 10
    assert len(earlier) == 80


def test_empty_side_errors_name_the_side():
    df = month_frame(3)
    with pytest.raises(ValueError, match="earlier"):
        temporal_split(df, "month", 12)
    with pytest.raises(ValueError, match="recent"):
        temporal_split(df, "month", 0)


def test_bad_time_column_rejected():
    df = month_frame(3)
    with pytest.raises(ValueError, match="month"):
        temporal_split(df.drop(columns=["month"]), "month", 1)
    bad = df.copy()
    bad.loc[0, "month"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        temporal_split(bad, "month", 1)
    text = df.assign(month=df["month"].astype(str))
    with pytest.raises(ValueError, match="numeric or datetime"):
        temporal_split(text, "month", 1)
    with pytest.raises(ValueError, match="window"):
        temporal_split(df, "month", 1.5)


def test_column_order_changes_digest():
    X, y = xy(month_frame())
    swapped = X[list(reversed(X.columns))]
    assert data_digest(X, y) != data_digest(swapped, y)


def test_log_dataset_input_retries_concurrent_dataset_insert(tmp_path,
                                                             monkeypatch):
    """Two sessions logging the same dataset to one experiment race on the
    dataset row; the loser retries once and records the association."""
    from mlflow.exceptions import MlflowException

    from hpo_template import data as data_mod
    from hpo_template import tracking

    client = tracking.make_client(f"sqlite:///{tmp_path}/mlflow.db")
    exp_id = client.create_experiment("ds_race")
    run = client.create_run(exp_id)

    real_log_inputs = client.log_inputs
    calls = []

    def fail_once(run_id, inputs):
        calls.append(1)
        if len(calls) == 1:
            raise MlflowException("duplicate key value violates unique "
                                  "constraint \"dataset_pk\"")
        return real_log_inputs(run_id, inputs)

    monkeypatch.setattr(client, "log_inputs", fail_once)
    X, y = make_tiny_xy()
    digest = data_mod.log_dataset_input(
        client, run.info.run_id, X, y, name="test", context="test",
    )
    assert len(calls) == 2
    assert digest == data_mod.data_digest(X, y)
    logged = client.get_run(run.info.run_id)
    assert logged is not None
