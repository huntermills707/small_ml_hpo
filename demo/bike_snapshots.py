"""Loader for monthly Bike Sharing snapshots + sliding-window hook.

Design D13: download the hourly Bike Sharing dataset once and cache it. The
primary path is OpenML via ``sklearn.datasets.fetch_openml`` (dataset 42712,
read with the ``liac-arff`` parser: sklearn's default pandas ARFF parser fails
on this dataset's boolean categories under pandas 3). OpenML's columns are
mapped onto the UCI schema and units, so both sources give identical frames.
The fallback is the UCI hourly CSV. Both paths cache to ``data_home`` so later
runs need no network.

Snapshot ``k`` is every row from the dataset's first ``k`` calendar months;
the target is the hourly rental count ``cnt``. Sessions split on the integer
``month_index`` column, so windows fall exactly on month boundaries.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
UCI_MEMBER = "hour.csv"
CACHE_NAME = "hour.csv"

FEATURE_COLUMNS = [
    "season", "holiday", "weekday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed", "month_index",
]


def default_data_home() -> Path:
    return Path(__file__).resolve().parent / "data"


def _normalize(
    frame: pd.DataFrame, *, year: str, month: str, count: str
) -> pd.DataFrame:
    """Shared schema: month_index + numeric features + cnt target."""
    df = pd.DataFrame({
        "month_index": frame[year].astype(int) * 12 + frame[month].astype(int),
        "cnt": frame[count].astype(float),
    })
    for col in FEATURE_COLUMNS[:-1]:  # features except month_index itself
        df[col] = frame[col].astype(float)
    return df


# OpenML 42712 encodes these as labels; UCI uses 1-based integer codes.
_OPENML_SEASON = {"spring": 1, "summer": 2, "fall": 3, "winter": 4}
_OPENML_WEATHER = {"clear": 1, "misty": 2, "rain": 3, "heavy_rain": 4}
_OPENML_BOOL = {"False": 0, "True": 1}


def _codes(series: pd.Series, mapping: dict[str, int], name: str) -> pd.Series:
    mapped = series.astype(str).map(mapping)
    if mapped.isna().any():
        unknown = sorted(set(series.astype(str)) - set(mapping))
        raise ValueError(f"OpenML column '{name}' has unexpected values {unknown}")
    return mapped.astype(float)


def _from_openml_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Map OpenML 42712's schema onto the UCI one (names, codes and units).

    UCI stores temp / 41, atemp / 50 and windspeed / 67 (the dataset's
    documented normalization), rounded as in its CSV; OpenML stores raw
    values. The mapping reproduces the UCI CSV exactly.
    """
    return pd.DataFrame({
        "month_index": frame["year"].astype(int) * 12 + frame["month"].astype(int),
        "cnt": frame["count"].astype(float),
        "season": _codes(frame["season"], _OPENML_SEASON, "season"),
        "holiday": _codes(frame["holiday"], _OPENML_BOOL, "holiday"),
        "weekday": frame["weekday"].astype(float),
        "workingday": _codes(frame["workingday"], _OPENML_BOOL, "workingday"),
        "weathersit": _codes(frame["weather"], _OPENML_WEATHER, "weather"),
        "temp": (frame["temp"].astype(float) / 41).round(2),
        "atemp": (frame["feel_temp"].astype(float) / 50).round(4),
        "hum": frame["humidity"].astype(float).round(2),
        "windspeed": (frame["windspeed"].astype(float) / 67).round(4),
    })


def _fetch_openml(data_home: Path) -> pd.DataFrame:
    """OpenML primary path (D13); raises if unavailable or unusable."""
    from sklearn.datasets import fetch_openml

    frame = fetch_openml(
        "Bike_Sharing_Demand", version=2, data_home=str(data_home),
        as_frame=True, parser="liac-arff",
    ).frame
    return _from_openml_frame(frame)


def _fetch_uci(data_home: Path) -> pd.DataFrame:
    """UCI CSV fallback (D13)."""
    with urllib.request.urlopen(UCI_URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        raw = archive.read(UCI_MEMBER).decode("utf-8")
    frame = pd.read_csv(io.StringIO(raw))
    return _normalize(frame, year="yr", month="mnth", count="cnt")


def _load_full(data_home: Path) -> pd.DataFrame:
    cache = data_home / CACHE_NAME
    expected = set(FEATURE_COLUMNS) | {"cnt"}
    if cache.exists():
        frame = pd.read_csv(cache)
        if set(frame.columns) == expected:
            return frame
        # stale cache written by an older loader schema: rebuild it
    data_home.mkdir(parents=True, exist_ok=True)
    try:
        frame = _fetch_openml(data_home)
    except Exception:
        frame = _fetch_uci(data_home)
    frame.to_csv(cache, index=False)
    return frame


def num_snapshots(data_home: Path | None = None) -> int:
    """The largest valid snapshot number."""
    home = Path(data_home) if data_home else default_data_home()
    full = _load_full(home)
    return int(full["month_index"].max())


def load_snapshot(k: int, data_home: Path | None = None) -> pd.DataFrame:
    """Snapshot ``k``: every row from the dataset's first ``k`` months."""
    home = Path(data_home) if data_home else default_data_home()
    full = _load_full(home)
    largest = int(full["month_index"].max())
    if k < 1 or k > largest:
        raise ValueError(
            f"snapshot {k} is out of range; the largest valid snapshot "
            f"number is {largest}"
        )
    snap = full[full["month_index"] <= k].reset_index(drop=True)
    return snap


def make_sliding_window_hook(months: int) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Hook keeping only the most recent ``months`` months (off by default)."""

    def hook(df: pd.DataFrame) -> pd.DataFrame:
        cutoff = int(df["month_index"].max()) - months
        return df[df["month_index"] > cutoff].copy()

    return hook
