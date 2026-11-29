"""Tests for data.py (tasks 3.1-3.2, specs/data-versioning)."""

import numpy as np
import pandas as pd
import pytest

from hpo_template.data import SplitConfig, compute_version, prepare_snapshot


def month_frame(n_months: int = 9, extra_cols: dict | None = None) -> pd.DataFrame:
    """Synthetic snapshot: one row per (month, hour-ish), months 1..n_months."""
    rows = []
    for m in range(1, n_months + 1):
        for h in range(4):
            rows.append({"month": m, "hour": h, "temp": float(m) + h / 10.0, "cnt": 100 * m + h})
    df = pd.DataFrame(rows)
    for name, values in (extra_cols or {}).items():
        df[name] = values
    return df


ONE_MONTH = SplitConfig(val_window=1, test_window=1)


# --- 3.1 snapshot preparation ---------------------------------------------

def test_temporal_split_nine_months():
    prepared = prepare_snapshot(
        month_frame(9), ONE_MONTH, time_col="month", target_col="cnt"
    )
    assert set(prepared.train["month"]) == set(range(1, 8))
    assert set(prepared.val["month"]) == {8}
    assert set(prepared.test["month"]) == {9}


def test_missing_column_error_names_it():
    with pytest.raises(ValueError, match="month"):
        prepare_snapshot(month_frame().drop(columns=["month"]), ONE_MONTH,
                         time_col="month", target_col="cnt")
    with pytest.raises(ValueError, match="cnt"):
        prepare_snapshot(month_frame().drop(columns=["cnt"]), ONE_MONTH,
                         time_col="month", target_col="cnt")


def test_empty_split_names_the_set():
    with pytest.raises(ValueError, match="train"):
        prepare_snapshot(month_frame(2), ONE_MONTH, time_col="month", target_col="cnt")


def test_hook_drops_old_rows_everywhere():
    def hook(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["month"] >= 3].copy()

    prepared = prepare_snapshot(
        month_frame(9), ONE_MONTH, time_col="month", target_col="cnt", hook=hook
    )
    assert set(prepared.train["month"]) == set(range(3, 8))
    assert prepared.train["month"].min() == 3
    assert prepared.val["month"].min() == 8


def test_no_hook_uses_snapshot_unchanged():
    df = month_frame(9)
    prepared = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    assert len(prepared.train) + len(prepared.val) + len(prepared.test) == len(df)


def test_hook_removing_required_column_fails():
    def hook(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=["month"])

    with pytest.raises(ValueError, match="month"):
        prepare_snapshot(month_frame(), ONE_MONTH, time_col="month",
                         target_col="cnt", hook=hook)


def test_missing_time_value_rejected_after_hook():
    def hook(df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        result.loc[0, "month"] = np.nan
        return result

    with pytest.raises(ValueError, match="month"):
        prepare_snapshot(month_frame(), ONE_MONTH, time_col="month",
                         target_col="cnt", hook=hook)


# --- 3.2 data version ------------------------------------------------------

def test_same_input_same_version():
    a = prepare_snapshot(month_frame(), ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(month_frame(), ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version == b.version


def test_shuffled_row_order_same_version():
    df = month_frame()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(shuffled, ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version == b.version


def test_reordered_columns_same_version():
    df = month_frame()
    reordered = df[["hour", "temp", "month", "cnt"]]
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(reordered, ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version == b.version


def test_single_changed_value_new_version():
    df = month_frame()
    changed = df.copy()
    changed.loc[changed["month"] == 3, "temp"] = changed.loc[changed["month"] == 3, "temp"] + 5.0
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(changed, ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version != b.version


def test_changed_window_new_version():
    df = month_frame()
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(df, SplitConfig(val_window=2, test_window=1),
                         time_col="month", target_col="cnt")
    assert a.version != b.version
    assert set(b.train["month"]) == set(range(1, 7))
    assert set(b.val["month"]) == {7, 8}


def test_restated_row_changes_version():
    df = month_frame()
    restated = df.copy()
    restated.loc[0, "cnt"] = restated.loc[0, "cnt"] + 1
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(restated, ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version != b.version


def test_added_column_recorded_not_blocking():
    df = month_frame()
    with_extra = df.copy()
    with_extra["humidity"] = np.linspace(0, 1, len(with_extra))
    a = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    b = prepare_snapshot(with_extra, ONE_MONTH, time_col="month", target_col="cnt")
    assert a.version != b.version
    assert "humidity" in b.feature_schema
    assert "humidity" not in a.feature_schema
    assert b.feature_schema["hour"] == a.feature_schema["hour"]


def test_label_recorded_alongside_version():
    prepared = prepare_snapshot(
        month_frame(), ONE_MONTH, time_col="month", target_col="cnt", label="2012-03"
    )
    assert prepared.label == "2012-03"
    assert prepared.version


def test_datetime_offsets_supported():
    dates = pd.date_range("2021-01-01", periods=90, freq="D")
    df = pd.DataFrame({
        "ts": dates,
        "x": np.arange(90, dtype=float),
        "y": np.arange(90, dtype=float) * 2,
    })
    split = SplitConfig(val_window=pd.DateOffset(days=10), test_window=pd.DateOffset(days=10))
    prepared = prepare_snapshot(df, split, time_col="ts", target_col="y")
    assert len(prepared.test) == 10
    assert len(prepared.val) == 10
    assert len(prepared.train) == 70


def test_offset_n_and_normalize_change_the_version():
    dates = pd.date_range("2021-01-01", periods=400, freq="h")
    df = pd.DataFrame({
        "ts": dates,
        "x": np.arange(400, dtype=float),
        "y": np.arange(400, dtype=float) * 2,
    })
    a = prepare_snapshot(df, SplitConfig(pd.DateOffset(n=1, days=1),
                                         pd.DateOffset(days=1)),
                         time_col="ts", target_col="y")
    b = prepare_snapshot(df, SplitConfig(pd.DateOffset(n=2, days=1),
                                         pd.DateOffset(days=1)),
                         time_col="ts", target_col="y")
    assert a.version != b.version


def test_version_requires_matching_split_config():
    df = month_frame()
    prepared = prepare_snapshot(df, ONE_MONTH, time_col="month", target_col="cnt")
    direct = compute_version(prepared.train, prepared.val, prepared.test,
                             ONE_MONTH, "month")
    assert direct == prepared.version


def test_signed_zero_rows_are_order_independent():
    train = pd.DataFrame({"month": [1, 1], "x": [-0.0, 0.0], "cnt": [1, 1]})
    val = pd.DataFrame({"month": [2], "x": [1.0], "cnt": [2]})
    test = pd.DataFrame({"month": [3], "x": [2.0], "cnt": [3]})
    first = compute_version(train, val, test, ONE_MONTH, "month")
    second = compute_version(train.iloc[::-1], val, test, ONE_MONTH, "month")
    assert first == second
