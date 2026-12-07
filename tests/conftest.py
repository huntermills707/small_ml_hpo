"""Shared test fixtures: a tiny learnable tabular dataset and search setup."""

import os
import shutil
import tempfile

# Ray's `uv run` integration (on by default) runs every Ray session's
# workers through `uv run` in a copy of the working directory, which builds
# a fresh ~1 GB .venv per ray.init under RAY_TMPDIR; a full test run then
# fills a 16 GB /tmp. The tests start local Ray clusters with this very
# interpreter, so the integration buys nothing here (hpo_template still
# ships to clusters via py_modules). Ray reads the flag at import time, so
# it is set before anything imports ray; an explicit setting wins.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@pytest.fixture(scope="session", autouse=True)
def ray_temp_dir():
    """Give Ray a throwaway temp root for this test run and delete it after.

    Ray otherwise leaves a ``/tmp/ray/session_*`` directory (logs, object
    spill, sockets) behind for every ``ray.init``, gigabytes per full run.
    The path must stay short: Ray's unix sockets live under it, and socket
    paths are capped (~103 bytes on macOS). So on POSIX it is rooted at
    ``/tmp`` rather than ``$TMPDIR``, which on macOS is a long
    ``/var/folders/...`` path (the same reason Ray itself defaults to
    ``/tmp/ray`` there).
    """
    previous = os.environ.get("RAY_TMPDIR")
    root = "/tmp" if os.name == "posix" and os.path.isdir("/tmp") else None
    path = tempfile.mkdtemp(prefix="hpo-ray-", dir=root)
    os.environ["RAY_TMPDIR"] = path
    try:
        yield path
    finally:
        import ray

        if ray.is_initialized():
            ray.shutdown()
        if previous is None:
            os.environ.pop("RAY_TMPDIR", None)
        else:
            os.environ["RAY_TMPDIR"] = previous
        shutil.rmtree(path, ignore_errors=True)


def make_tiny_frame(seed: int = 42, n_months: int = 10, rows_per_month: int = 50) -> pd.DataFrame:
    """Ten months, 50 rows each; y is a noisy linear signal of two features."""
    rng = np.random.default_rng(seed)
    rows = []
    for month in range(1, n_months + 1):
        x1 = rng.normal(size=rows_per_month)
        x2 = rng.normal(size=rows_per_month)
        y = 2.0 * x1 + 1.0 * x2 + 0.5 * month + rng.normal(scale=0.1, size=rows_per_month)
        rows.append(pd.DataFrame({"month": month, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(rows, ignore_index=True)


def make_tiny_xy(seed: int = 42, n_months: int = 8):
    """Train-frame features/target split off the tiny frame's early months."""
    df = make_tiny_frame(seed=seed, n_months=n_months)
    X = df[["x1", "x2"]]
    y = df["y"]
    return X, y


@pytest.fixture(scope="session")
def tiny_estimator() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(n_estimators=30, verbosity=-1)),
    ])


@pytest.fixture(scope="session")
def tiny_distributions() -> dict:
    return {
        "model__learning_rate": FloatDistribution(low=0.01, high=0.3, log=True),
        "model__num_leaves": IntDistribution(low=2, high=64),
        "model__reg_alpha": FloatDistribution(low=1e-8, high=10.0, log=True),
    }


@pytest.fixture(scope="session")
def tiny_defaults() -> dict:
    return {
        "model__learning_rate": 0.05,
        "model__num_leaves": 16,
        "model__reg_alpha": 1e-3,
    }


def good_config(lr: float = 0.05, leaves: int = 8, alpha: float = 1e-3) -> dict:
    return {
        "model__learning_rate": lr,
        "model__num_leaves": leaves,
        "model__reg_alpha": alpha,
    }
