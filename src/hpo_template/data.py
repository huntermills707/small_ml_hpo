"""Snapshot -> hook -> temporal split -> content-derived data version.

Design D6: the data version is a hash of the *split contents* (after the
preprocessing hook) plus the split configuration, so it identifies exactly
what the models trained on. Rows are sorted before hashing so loader row
order never changes the version.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

# A window is either a whole number of time-column units (int) or a
# pandas DateOffset for real timestamps (e.g. pd.DateOffset(months=1)).
Window = int | pd.DateOffset

Hook = Callable[[pd.DataFrame], pd.DataFrame]
Loader = Callable[[], pd.DataFrame]


@dataclass(frozen=True)
class SplitConfig:
    """Configurable temporal windows: validation and test, most recent last."""

    val_window: Window
    test_window: Window


@dataclass
class PreparedData:
    """The session's split data plus its content-derived identity."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    version: str
    feature_schema: dict[str, str] = field(default_factory=dict)
    label: str | None = None
    time_col: str = "time"
    target_col: str = "target"

    @property
    def features(self) -> list[str]:
        """Model input columns: everything except target and the time key."""
        return [c for c in self.train.columns
                if c not in (self.target_col, self.time_col)]


def _window_json(window: Window) -> Any:
    if isinstance(window, pd.DateOffset):
        # kwds alone is not unique: n and normalize live outside kwds.
        return {
            "offset": {
                "type": type(window).__name__,
                "n": window.n,
                "normalize": bool(window.normalize),
                "kwds": dict(sorted(window.kwds.items())),
            }
        }
    if isinstance(window, int) and not isinstance(window, bool):
        return {"units": window}
    raise ValueError(
        f"split window must be an int or pd.DateOffset, got {window!r}"
    )


def _check_time_column(df: pd.DataFrame, time_col: str) -> None:
    col = df[time_col]
    if col.isna().any():
        raise ValueError(f"time column '{time_col}' contains missing values")
    if not (
        pd.api.types.is_numeric_dtype(col)
        or pd.api.types.is_datetime64_any_dtype(col)
    ):
        raise ValueError(
            f"time column '{time_col}' must be numeric or datetime, got dtype {col.dtype}"
        )


def _split_by_time(
    df: pd.DataFrame, time_col: str, split: SplitConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _check_time_column(df, time_col)
    times = df[time_col]
    t_max = times.max()
    test_cut = t_max - split.test_window
    val_cut = test_cut - split.val_window
    test = df[times > test_cut]
    val = df[(times <= test_cut) & (times > val_cut)]
    train = df[times <= val_cut]
    return train, val, test


def _sorted_for_hash(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    other = sorted(c for c in df.columns if c != time_col)
    return df.sort_values(by=[time_col, *other], kind="stable")


def _hash_frame(h: hashlib._Hash, df: pd.DataFrame, time_col: str) -> None:
    ordered = _sorted_for_hash(df, time_col)
    columns = sorted(ordered.columns)
    # hash_pandas_object is column-order sensitive; hash in canonical order
    # so reordering columns does not change the version.
    ordered = ordered[columns]
    h.update(json.dumps(columns).encode("utf-8"))
    dtypes = {c: str(ordered[c].dtype) for c in columns}
    h.update(json.dumps(dtypes, sort_keys=True).encode("utf-8"))
    hashed = pd.util.hash_pandas_object(ordered, index=False)
    h.update(hashed.sort_values().to_numpy(dtype="<u8").tobytes())


def compute_version(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    split: SplitConfig,
    time_col: str,
) -> str:
    """SHA-256 over split config + per-split sorted columns, dtypes, contents."""
    h = hashlib.sha256()
    h.update(
        json.dumps(
            {
                "time_col": time_col,
                "val_window": _window_json(split.val_window),
                "test_window": _window_json(split.test_window),
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    for name, part in (("train", train), ("val", val), ("test", test)):
        h.update(name.encode("utf-8"))
        _hash_frame(h, part, time_col)
    return h.hexdigest()


def prepare_snapshot(
    df: pd.DataFrame,
    split: SplitConfig,
    time_col: str,
    target_col: str,
    hook: Hook | None = None,
    label: str | None = None,
) -> PreparedData:
    """Validate columns, apply the optional hook, split by time, version.

    Fails before any trial could run: missing columns, a bad time column,
    or an empty train/validation/test set each raise a ValueError naming
    the problem.
    """
    missing = [c for c in (time_col, target_col) if c not in df.columns]
    if missing:
        raise ValueError(f"snapshot is missing required column(s): {', '.join(missing)}")

    work = df if hook is None else hook(df)
    for col in (time_col, target_col):
        if col not in work.columns:
            raise ValueError(
                f"preprocessing hook removed required column '{col}'"
            )

    train, val, test = _split_by_time(work, time_col, split)
    empty = [
        name
        for name, part in (("train", train), ("validation", val), ("test", test))
        if len(part) == 0
    ]
    if empty:
        raise ValueError(f"temporal split left empty set(s): {', '.join(empty)}")

    version = compute_version(train, val, test, split, time_col)
    feature_schema = {
        c: str(work[c].dtype) for c in work.columns if c != target_col
    }
    return PreparedData(
        train=train,
        val=val,
        test=test,
        version=version,
        feature_schema=feature_schema,
        label=label,
        time_col=time_col,
        target_col=target_col,
    )
