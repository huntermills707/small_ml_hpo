"""THE file users edit: loader, hook, search space, fixed params, metric,
columns and windows.

Every field is a plain Python object. Replace the synthetic loader and search
space with your own; keep the names. See README.md, "Adapting the template".
"""

import numpy as np
import pandas as pd

from hpo_template.config import MetricConfig
from hpo_template.data import SplitConfig
from hpo_template.space import Param, Space

# --- data -------------------------------------------------------------------
# time_col:     column used for the temporal split (numeric periods or dates).
# target_col:   the column the model predicts.
time_col = "month"
target_col = "y"


def loader() -> pd.DataFrame:
    """Return the complete current snapshot as one DataFrame.

    This default builds a small synthetic ten-month frame so the template runs
    out of the box. Replace it with your own snapshot loader: a full table for
    this refresh, including the time and target columns — never an increment.
    """
    rng = np.random.default_rng(42)
    rows = []
    for month in range(1, 11):
        x1 = rng.normal(size=50)
        x2 = rng.normal(size=50)
        y = 2.0 * x1 + 1.0 * x2 + 0.5 * month + rng.normal(scale=0.1, size=50)
        rows.append(pd.DataFrame({"month": month, "x1": x1, "x2": x2, "y": y}))
    return pd.concat(rows, ignore_index=True)


def _sliding_window_example(df: pd.DataFrame) -> pd.DataFrame:
    """Example hook: keep only the most recent six months.

    Disabled by default. To enable, set ``hook = _sliding_window_example``
    below (or write your own).
    """
    return df[df[time_col] >= df[time_col].max() - 5].copy()


# Optional preprocessing hook applied to the snapshot before splitting.
# None means the snapshot is used exactly as the loader returned it.
hook = None


# --- split ------------------------------------------------------------------
# Window lengths in the units of time_col (int) or pandas DateOffsets.
split = SplitConfig(val_window=1, test_window=1)

# --- model and metric -------------------------------------------------------
# metric.name must be a LightGBM eval metric name; supported for the final
# test-set comparison: rmse, mae (l1), mse (l2), r2.
metric = MetricConfig(name="rmse", direction="minimize")

# Fixed LightGBM parameters for every trial; searchable hyperparameters belong
# in the space below, not here.
fixed_params = {
    "objective": "regression",
    "metric": "rmse",
    "verbosity": -1,
}

# Training limits: ASHA brackets run from grace_period up to num_boost_round.
num_boost_round = 100
early_stopping_rounds = 20

# --- search space -----------------------------------------------------------
# Kinds: float, logfloat, int (bounds inclusive), categorical (choices).
# default is optional; declared defaults are used to fill added
# hyperparameters into seeds under the "defaults" compatibility policy.
space = [
    Param("learning_rate", "logfloat", low=0.01, high=0.3, default=0.05),
    Param("num_leaves", "int", low=2, high=64, default=16),
    Param("reg_alpha", "logfloat", low=1e-8, high=10.0, default=1e-3),
]

# --- tracking and promotion -------------------------------------------------
experiment_name = "hpo_template"      # MLflow experiment for all sessions.
model_name = "hpo_champion"           # registered model for promotion.
promotion_margin = 0.0                # challenger must win by more than this.
