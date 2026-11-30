"""Shared test fixtures: a tiny learnable tabular dataset."""

import numpy as np
import pandas as pd
import pytest

from hpo_template.config import MetricConfig, UserConfig
from hpo_template.data import SplitConfig, prepare_snapshot
from hpo_template.space import Param, Space


def make_tiny_frame(seed: int = 42) -> pd.DataFrame:
    """Ten months, 50 rows each; y is a noisy linear signal of two features."""
    rng = np.random.default_rng(seed)
    rows = []
    for month in range(1, 11):
        x1 = rng.normal(size=50)
        x2 = rng.normal(size=50)
        y = 2.0 * x1 + 1.0 * x2 + 0.5 * month + rng.normal(scale=0.1, size=50)
        rows.append(pd.DataFrame({"month": month, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="session")
def tiny_space() -> Space:
    return Space([
        Param("learning_rate", "logfloat", low=0.01, high=0.3, default=0.05),
        Param("num_leaves", "int", low=2, high=64, default=16),
        Param("reg_alpha", "logfloat", low=1e-8, high=10.0, default=1e-3),
    ])


@pytest.fixture(scope="session")
def tiny_prepared():
    return prepare_snapshot(
        make_tiny_frame(),
        SplitConfig(val_window=1, test_window=1),
        time_col="month",
        target_col="y",
    )


@pytest.fixture(scope="session")
def tiny_user_config(tiny_space, tiny_prepared) -> UserConfig:
    return UserConfig(
        loader=lambda: make_tiny_frame(),
        space=tiny_space,
        fixed_params={"objective": "regression", "metric": "rmse", "verbosity": -1},
        metric=MetricConfig(name="rmse", direction="minimize"),
        time_col="month",
        target_col="y",
        split=SplitConfig(val_window=1, test_window=1),
        num_boost_round=30,
        early_stopping_rounds=8,
    )


def good_seed(lr: float = 0.05, leaves: int = 8, alpha: float = 1e-3) -> dict:
    return {"learning_rate": lr, "num_leaves": leaves, "reg_alpha": alpha}
