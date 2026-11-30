"""LightGBM trial function + per-round reporting callback.

Design D5: we own a roughly ten-line reporting callback instead of Ray's
built-in LightGBM callbacks, which have moved and been renamed across Ray 2.x
releases. Two stopping mechanisms coexist: LightGBM's own early stopping ends
a single trial; ASHA stops trials relative to each other.

Ray 2.60 specifics (learned the hard way): ``ray.train.report`` raises inside
function trainables, so we use ``tune.report`` (which takes a single dict and
auto-assigns ``training_iteration``); and ASHA stops a trial by raising
``SystemExit(0)`` *inside* ``tune.report()`` when the trial reaches ``max_t`` —
by which point the AIR session is already torn down, so post-hoc reports from
the trainable are no-ops and the driver classifies outcomes from the recorded
stream (see tuning.TrialRecord).

LightGBM metric names: the session metric name is used verbatim as the
reported key, but ``booster.best_score`` stores values under LightGBM's
canonical names (``mae`` -> ``l1``, ``mse`` -> ``l2``), so we never look up a
metric by name there.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import pandas as pd
from ray import tune

from hpo_template.data import PreparedData


def _report_each_round(
    metric_name: str, direction: str, num_boost_round: int, state: dict[str, Any]
):
    """LightGBM callback reporting the validation metric every round.

    On the final scheduled round the reported value is the best-so-far, not
    the current round's: ASHA stops a full-length trial by raising
    ``SystemExit`` inside this very report, and that last record is what the
    driver keeps as the trial's final metric.
    """

    def callback(env: lgb.CallbackEnv) -> None:
        value = env.evaluation_result_list[0][2]
        if direction == "minimize":
            if value < state["best_metric"]:
                state["best_metric"] = value
                state["best_iteration"] = env.iteration + 1
        else:
            if value > state["best_metric"]:
                state["best_metric"] = value
                state["best_iteration"] = env.iteration + 1
        state["last_metric"] = value
        state["last_iteration"] = env.iteration
        # Ray adds "training_iteration" automatically on every report; that
        # counter also counts our final summary report, so boosting_rounds
        # carries the true round count. LightGBM does not populate its own
        # best_iteration reliably during callbacks, so we track it directly.
        report_value = (
            state["best_metric"] if env.iteration >= num_boost_round - 1 else value
        )
        tune.report({
            metric_name: report_value,
            "boosting_rounds": env.iteration + 1,
            "best_iteration": state.get("best_iteration", env.iteration + 1),
        })

    return callback


def lightgbm_trial(
    config: dict[str, Any],
    data: PreparedData | None = None,
    fixed_params: dict[str, Any] | None = None,
    metric_name: str = "rmse",
    direction: str = "minimize",
    num_boost_round: int = 200,
    early_stopping_rounds: int = 50,
    seed: int = 0,
) -> None:
    """Ray Tune trainable: train LightGBM with per-round ASHA reporting."""
    if data is None or fixed_params is None:
        raise RuntimeError("trainable requires data and fixed_params (use tune.with_parameters)")

    # The time column is the split key, not a feature; engineered time
    # features belong in the loader/hook as numeric columns.
    features = data.features

    train_set = lgb.Dataset(
        data.train[features], label=data.train[data.target_col], feature_name=features
    )
    val_set = lgb.Dataset(
        data.val[features], label=data.val[data.target_col], reference=train_set
    )

    params = {**fixed_params, **config, "seed": seed, "verbosity": -1}
    # The session's metric is authoritative; a stale "metric" in fixed_params
    # must not silently change what the search optimizes and scores.
    params["metric"] = metric_name

    init_best = float("inf") if direction == "minimize" else float("-inf")
    state: dict[str, Any] = {"best_metric": init_best}
    callbacks = [
        lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False),
        _report_each_round(metric_name, direction, num_boost_round, state),
    ]

    try:
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=num_boost_round,
            valid_sets=[val_set],
            valid_names=["val"],
            callbacks=callbacks,
        )
    except SystemExit:
        # ASHA stopped this trial by raising SystemExit(0) inside the report
        # that hit a stopping point; the AIR session is already torn down, so
        # our follow-up report is best-effort. The driver classifies the
        # outcome from the recorded iterations (see tuning.TrialRecord):
        # a trial stopped at the full budget completed; earlier means pruned.
        rounds_reported = state.get("last_iteration", -1) + 1
        outcome = "completed" if rounds_reported >= num_boost_round else "pruned"
        try:
            tune.report(
                {metric_name: state.get("last_metric", float("nan")),
                 "boosting_rounds": rounds_reported,
                 "outcome": outcome}
            )
        except SystemExit:
            pass
        return

    best_iteration = booster.best_iteration or num_boost_round
    if booster.best_score:
        # best_score keys are LightGBM's canonical names (mae->l1, mse->l2);
        # there is exactly one eval metric, so take the first entry.
        best_metric = next(iter(booster.best_score["val"].values()))
    else:
        best_metric = state.get("last_metric", float("nan"))
    tune.report(
        {metric_name: best_metric,
         "best_iteration": best_iteration,
         "boosting_rounds": state["last_iteration"] + 1,
         "outcome": "completed"}
    )
