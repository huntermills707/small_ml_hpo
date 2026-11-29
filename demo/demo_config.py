"""Demo's version of user_config.py: Bike Sharing snapshots, RMSE, LightGBM.

Mirrors the fields of the top-level ``user_config.py`` (see README,
"Adapting the template") with demo values. The loader is parameterized by
snapshot number; ``build_user_config`` assembles a typed UserConfig for one
session.
"""

from __future__ import annotations

from pathlib import Path

from hpo_template.config import MetricConfig, UserConfig
from hpo_template.data import SplitConfig
from hpo_template.space import Param, Space
from demo import bike_snapshots as bikes

# Sessions split on the integer month index, so the one-month validation and
# test windows fall exactly on month boundaries (spec: month 6 is the test
# set, month 5 the validation set, of snapshot 6).
time_col = "month_index"
target_col = "cnt"

split = SplitConfig(val_window=1, test_window=1)

metric = MetricConfig(name="rmse", direction="minimize")

fixed_params = {
    "objective": "regression",
    "metric": "rmse",
    "bagging_freq": 1,
    "verbosity": -1,
}

num_boost_round = 200
early_stopping_rounds = 50

space = [
    Param("learning_rate", "logfloat", low=0.01, high=0.3, default=0.05),
    Param("num_leaves", "int", low=8, high=128, default=31),
    Param("max_depth", "int", low=3, high=12, default=6),
    Param("min_child_samples", "int", low=5, high=100, default=20),
    Param("reg_alpha", "logfloat", low=1e-8, high=10.0, default=1e-3),
    Param("subsample", "float", low=0.5, high=1.0, default=0.9),
]

experiment_name = "bike_sharing_demo"
model_name = "bike_sharing_champion"
promotion_margin = 0.0

# Optional preprocessing hook: keep only the most recent N months.
# Off by default; enable with e.g. hook = bikes.make_sliding_window_hook(6).
hook = None


def build_loader(k: int, data_home: Path | None = None):
    return lambda: bikes.load_snapshot(k, data_home)


def build_user_config(k: int, data_home: Path | None = None) -> UserConfig:
    return UserConfig(
        loader=build_loader(k, data_home),
        hook=hook,
        space=Space(list(space)),
        fixed_params=dict(fixed_params),
        metric=metric,
        time_col=time_col,
        target_col=target_col,
        split=split,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
        experiment_name=experiment_name,
        model_name=model_name,
        promotion_margin=promotion_margin,
    )
