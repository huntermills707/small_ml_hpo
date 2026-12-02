"""User-callable temporal split helper (design D6).

Splitting is the user's job; this helper just divides a table by a time
column into all rows earlier than the most recent window and the rows of
the window itself. Applied twice it yields test, validation and training
sets.
"""

from __future__ import annotations

import pandas as pd

# A window is either a whole number of time-column units (int) or a
# pandas DateOffset for real timestamps (e.g. pd.DateOffset(months=1)).
Window = int | pd.DateOffset


def _check_time_column(df: pd.DataFrame, time_col: str) -> None:
    if time_col not in df.columns:
        raise ValueError(f"table is missing the time column '{time_col}'")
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


def temporal_split(
    df: pd.DataFrame, time_col: str, window: Window
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (earlier, recent) by the most recent ``window``.

    ``window`` is a whole number of time-column units (int) or a
    ``pd.DateOffset``. A split that leaves either side empty fails with an
    error naming the empty side.
    """
    _check_time_column(df, time_col)
    if not isinstance(window, pd.DateOffset) and (
        isinstance(window, bool) or not isinstance(window, int)
    ):
        raise ValueError(
            f"split window must be an int or pd.DateOffset, got {window!r}"
        )
    times = df[time_col]
    cut = times.max() - window
    recent = df[times > cut]
    earlier = df[times <= cut]
    if len(recent) == 0:
        raise ValueError(
            f"temporal split with window {window!r} left the recent side empty"
        )
    if len(earlier) == 0:
        raise ValueError(
            f"temporal split with window {window!r} left the earlier side empty"
        )
    return earlier, recent
