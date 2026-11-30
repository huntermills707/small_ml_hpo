"""Dataclasses for session settings; loads the user module.

Design D1: the user edits one Python module exposing plain objects (a loader
function, an optional hook, a search space, fixed LightGBM params, a metric
with direction, columns, windows). ``load_user_config`` imports such a file
and returns a typed :class:`UserConfig`.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hpo_template.data import Hook, Loader, SplitConfig
from hpo_template.space import Param, Space

MODES = ("fresh", "warm", "greedy")
POLICIES = ("fresh", "defaults")


@dataclass
class SessionSettings:
    """Everything that determines one session's behavior (design D11).

    Behavior is fully determined by mode, ``n``, ``m``, budget, parent IDs,
    ``gamma``, the compatibility policy and ``allow_no_baseline``.
    """

    mode: str
    n: int = 1
    m: int = 0
    budget: int = 0
    parents: list[str] = field(default_factory=list)
    gamma: float = 0.8
    label: str | None = None
    policy: str = "defaults"
    allow_no_baseline: bool = False
    seed: int = 0

    def validate(self) -> None:
        """Reject invalid sessions before anything is recorded."""
        if self.mode not in MODES:
            raise ValueError(
                f"unknown mode '{self.mode}'; valid modes: {', '.join(MODES)}"
            )
        if self.policy not in POLICIES:
            raise ValueError(
                f"unknown policy '{self.policy}'; valid policies: {', '.join(POLICIES)}"
            )
        if self.n < 0 or self.m < 0 or self.budget < 0:
            raise ValueError(
                f"n, m and budget must be non-negative, got "
                f"n={self.n}, m={self.m}, budget={self.budget}"
            )
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(
                f"gamma must be in the valid range (0, 1], got {self.gamma}"
            )
        if self.mode == "fresh":
            if self.budget < self.m:
                raise ValueError(
                    f"budget must be at least m ({self.m}) for fresh mode, "
                    f"got {self.budget}"
                )
        if self.mode == "warm":
            if not self.parents:
                raise ValueError("parent runs are required for warm mode")
            if self.n < 1:
                raise ValueError(f"n (seed count) must be at least 1, got {self.n}")
            if self.budget < self.n + self.m:
                raise ValueError(
                    f"budget must be at least n + m ({self.n + self.m}) for warm "
                    f"mode, got {self.budget}"
                )
        if self.mode == "greedy":
            if not self.parents:
                raise ValueError("parent runs are required for greedy mode")
            if self.n < 1:
                raise ValueError(f"n (seed count) must be at least 1, got {self.n}")


@dataclass
class MetricConfig:
    """The session metric: LightGBM eval name plus comparison direction."""

    name: str  # LightGBM eval metric name, e.g. "rmse"
    direction: str  # "minimize" | "maximize"

    def __post_init__(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(
                f"metric direction must be minimize or maximize, got '{self.direction}'"
            )

    @property
    def mode(self) -> str:
        """Ray Tune / Optuna mode string."""
        return "min" if self.direction == "minimize" else "max"


@dataclass
class UserConfig:
    """Typed view of the user module (design D1)."""

    loader: Loader
    space: Space
    fixed_params: dict[str, Any]
    metric: MetricConfig
    time_col: str
    target_col: str
    split: SplitConfig
    num_boost_round: int
    early_stopping_rounds: int
    hook: Hook | None = None
    experiment_name: str = "hpo_template"
    model_name: str = "hpo_champion"
    # Promotion comparison margin, in the metric's units.
    promotion_margin: float = 0.0

    @staticmethod
    def from_module(module: Any) -> "UserConfig":
        def required(attr: str) -> Any:
            if not hasattr(module, attr):
                raise AttributeError(
                    f"user config module is missing required attribute '{attr}'"
                )
            return getattr(module, attr)

        space_obj = required("space")
        if isinstance(space_obj, (list, tuple)):
            space_obj = Space(list(space_obj))
        if not isinstance(space_obj, Space):
            raise TypeError("'space' must be a hpo_template.space.Space or a list of Param")

        metric = required("metric")
        if isinstance(metric, dict):
            metric = MetricConfig(name=metric["name"], direction=metric["direction"])
        if not isinstance(metric, MetricConfig):
            raise TypeError("'metric' must be a MetricConfig or a dict with name/direction")

        promotion_margin = float(getattr(module, "promotion_margin", 0.0))
        if promotion_margin < 0:
            raise ValueError(
                f"promotion_margin must be non-negative, got {promotion_margin}"
            )

        return UserConfig(
            loader=required("loader"),
            hook=getattr(module, "hook", None),
            space=space_obj,
            fixed_params=dict(required("fixed_params")),
            metric=metric,
            time_col=required("time_col"),
            target_col=required("target_col"),
            split=required("split"),
            num_boost_round=int(required("num_boost_round")),
            early_stopping_rounds=int(required("early_stopping_rounds")),
            experiment_name=getattr(module, "experiment_name", "hpo_template"),
            model_name=getattr(module, "model_name", "hpo_champion"),
            promotion_margin=promotion_margin,
        )


def load_user_config(path: str | Path) -> UserConfig:
    """Import the user module by path and return its typed config."""
    path = Path(path)
    spec = importlib.util.spec_from_file_location("hpo_user_config", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load user config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return UserConfig.from_module(module)


# Defaults for ASHA and trial concurrency (design D4; tuned for small data).
DEFAULT_GRACE_PERIOD = 10
DEFAULT_REDUCTION_FACTOR = 3
DEFAULT_MAX_CONCURRENT = 4
