"""Refit, test comparison, registry versions and champion alias.

Designs D8/D9 and the model-promotion spec. After each session the challenger
(best completed trial) and the current champion are refit on the current
snapshot's train+validation data, scored on the held-out test set the search
never saw, and the winner is registered as a new model version carrying the
``champion`` alias. A retained champion still gains a new version trained on
the current snapshot. Both refits share one seed, and the challenger must beat
the champion by more than a configurable margin.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
from filelock import FileLock

from hpo_template.data import PreparedData
from hpo_template.seeds import OUTCOME_COMPLETED, TrialRow, canonical_config
from hpo_template.space import _MISSING, Space

CHAMPION_ALIAS = "champion"

# LightGBM parameter aliases for the boosting-round count. These take
# precedence over the num_boost_round function argument, so they must be
# stripped when the caller's chosen training length must win.
ITER_COUNT_ALIASES = frozenset({
    "num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees",
    "num_round", "num_rounds", "nrounds", "num_boost_round", "n_estimators",
    "max_iter",
})


def _promotion_lock(model_name: str) -> FileLock:
    import mlflow

    identity = f"{mlflow.get_tracking_uri()}\0{model_name}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    path = Path(tempfile.gettempdir()) / "hpo-template-locks" / f"{digest}.lock"
    return FileLock(path)


SUPPORTED_TEST_METRICS = ("rmse", "mae", "mse", "r2", "l1", "l2")

DECISION_FIRST = "first promotion"
DECISION_CHALLENGER = "challenger promoted"
DECISION_RETAINED = "champion retained"
DECISION_NO_BASELINE = "promoted without baseline"


@dataclass
class PromotionOutcome:
    decision: str
    challenger_test: float | None
    champion_test: float | None
    margin: float
    champion_version: int
    config: dict[str, Any]  # the winning config (full, resolved)
    training_length: int


@dataclass
class ChampionInfo:
    config: dict[str, Any]
    version: int


def pick_challenger(rows: list[TrialRow], direction: str) -> TrialRow:
    """Best completed trial in the session's direction."""
    completed = [r for r in rows if r.outcome == OUTCOME_COMPLETED]
    if not completed:
        raise ValueError(
            "no trial completed in this session; cannot select a challenger"
        )
    if direction == "minimize":
        return min(completed, key=lambda r: r.metric)  # type: ignore[type-var]
    return max(completed, key=lambda r: r.metric)  # type: ignore[type-var]


def get_champion(client: Any, model_name: str) -> ChampionInfo | None:
    """The current champion's config, read from the alias's version tags.

    Returns None only for a confirmed absence (no model, no champion alias);
    other lookup failures propagate so a transient error cannot bypass the
    baseline comparison.
    """
    from mlflow.exceptions import MlflowException

    try:
        alias = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
        version = client.get_model_version(model_name, alias.version)
    except MlflowException as exc:
        code = str(getattr(exc, "error_code", ""))
        if code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise
    config_json = version.tags.get("config")
    if config_json is None:
        # The alias points at a version we cannot reconstruct; fail loudly
        # rather than promoting without a baseline comparison.
        raise ValueError(
            f"champion version {alias.version} of '{model_name}' has no "
            "config tag; refusing to promote without a baseline"
        )
    return ChampionInfo(config=json.loads(config_json), version=alias.version)


def assert_scorable(metric_name: str) -> None:
    """Reject metrics the test-set comparison cannot score, before tuning."""
    if metric_name not in SUPPORTED_TEST_METRICS:
        raise ValueError(
            f"metric '{metric_name}' cannot be scored on the test set; "
            f"supported: {', '.join(SUPPORTED_TEST_METRICS)}"
        )


def check_champion_runnable(
    config: dict[str, Any], space: Space, policy: str
) -> tuple[bool, dict[str, Any], str | None]:
    """Runnable iff config names match the space, after defaults are filled.

    Declared defaults are filled in only under the ``defaults`` policy (spec);
    under ``fresh`` a champion missing an added hyperparameter is not runnable.
    Values outside current bounds are explicitly allowed. Returns
    (ok, filled_config, offending_name).
    """
    filled = dict(config)
    missing = []
    for name in space.names:
        if name not in filled:
            if policy == "defaults" and space[name].default is not _MISSING:
                filled[name] = space[name].default
            else:
                missing.append(name)
    extras = [n for n in filled if n not in space.names]
    if extras:
        return False, filled, extras[0]
    if missing:
        return False, filled, missing[0]
    return True, filled, None


def _not_runnable_error(
    champion: ChampionInfo, offending: str | None, space: Space, policy: str
) -> ValueError:
    """Error for an unrunnable champion, naming the hyperparameter and the fix."""
    if offending is not None and offending not in space.names:
        why = (f"it uses hyperparameter '{offending}', which the current "
               "search space no longer has")
    else:
        why = (f"it lacks hyperparameter '{offending}', which the current "
               "search space adds" + (
                   " with no declared default" if policy == "defaults"
                   else " (the 'fresh' policy fills no defaults)"))
    return ValueError(
        f"champion config (version {champion.version}) is not runnable: {why}; "
        "pass --allow-no-baseline (allow_no_baseline=True) to promote the "
        "challenger without a baseline comparison"
    )


def require_runnable_baseline(
    client: Any, model_name: str, space: Space, settings: Any
) -> None:
    """Fail before any trial runs if promotion is bound to fail.

    Whether the champion's config is runnable depends only on the registry
    and the current search space, so a session that would fail at the
    promotion step (spec: model-promotion, "Champion config must be
    runnable") is rejected before it spends its trial budget. This mostly
    catches forced-fresh sessions after a hyperparameter was removed or
    added. :func:`run` repeats the check, since the registry may change while
    the session runs.
    """
    champion = get_champion(client, model_name)
    if champion is None or settings.allow_no_baseline:
        return
    ok, _, offending = check_champion_runnable(champion.config, space, settings.policy)
    if not ok:
        raise _not_runnable_error(champion, offending, space, settings.policy)


def score_metric(metric_name: str, y_true: Any, y_pred: Any) -> float:
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    try:
        from sklearn.metrics import root_mean_squared_error

        rmse = lambda yt, yp: float(root_mean_squared_error(yt, yp))  # noqa: E731
    except ImportError:  # older sklearn
        rmse = lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))  # noqa: E731
    scorers = {
        "rmse": rmse,
        "mae": lambda yt, yp: float(mean_absolute_error(yt, yp)),
        "mse": lambda yt, yp: float(mean_squared_error(yt, yp)),
        "r2": lambda yt, yp: float(r2_score(yt, yp)),
        # LightGBM aliases (see LightGBM's parameter docs).
        "l1": lambda yt, yp: float(mean_absolute_error(yt, yp)),
        "l2": lambda yt, yp: float(mean_squared_error(yt, yp)),
    }
    if metric_name not in scorers:
        raise ValueError(f"unsupported metric '{metric_name}' for test scoring")
    return scorers[metric_name](y_true, y_pred)


def determine_training_length(
    config: dict[str, Any],
    data: PreparedData,
    rows: list[TrialRow],
    *,
    fixed_params: dict[str, Any],
    metric_name: str,
    num_boost_round: int,
    early_stopping_rounds: int,
    seed: int,
) -> int:
    """Training length from the current snapshot (design D8).

    Reuse the length of this session's completed trial with the exact config;
    otherwise run one validation fit with early stopping on the current
    validation set.
    """
    wanted = canonical_config(config)
    for row in rows:
        if row.outcome == OUTCOME_COMPLETED and canonical_config(row.config) == wanted:
            # Design D8 step 1: reuse the trial's best iteration; fall back
            # to the recorded training length when it is unavailable.
            return int(row.best_iteration or row.training_length
                       or num_boost_round)

    features = data.features
    train_set = lgb.Dataset(data.train[features], label=data.train[data.target_col])
    val_set = lgb.Dataset(data.val[features], label=data.val[data.target_col],
                          reference=train_set)
    params = {**fixed_params, **config, "seed": seed, "verbosity": -1,
              "metric": metric_name}
    params = {k: v for k, v in params.items() if k not in ITER_COUNT_ALIASES}
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(early_stopping_rounds,
                                      first_metric_only=True, verbose=False)],
    )
    return int(booster.best_iteration or num_boost_round)


def refit(
    config: dict[str, Any],
    data: PreparedData,
    *,
    fixed_params: dict[str, Any],
    metric_name: str,
    length: int,
    seed: int,
) -> lgb.Booster:
    """Refit on train+validation combined with a fixed training length."""
    import pandas as pd

    trainval = pd.concat([data.train, data.val], ignore_index=True)
    features = data.features
    train_set = lgb.Dataset(trainval[features], label=trainval[data.target_col])
    params = {**fixed_params, **config, "seed": seed, "verbosity": -1,
              "metric": metric_name}
    params = {k: v for k, v in params.items() if k not in ITER_COUNT_ALIASES}
    return lgb.train(params, train_set, num_boost_round=length)


def beats(challenger: float, champion: float, margin: float, direction: str) -> bool:
    """Challenger wins only by more than the margin, in the metric direction."""
    return (champion - challenger > margin) if direction == "minimize" else (
        challenger - champion > margin
    )


def _run_unlocked(
    client: Any,
    *,
    parent_run_id: str,
    model_name: str,
    rows: list[TrialRow],
    data: PreparedData,
    user_cfg: Any,
    space: Space,
    settings: Any,
) -> PromotionOutcome:
    """Run promotion for one session; returns the outcome it records.

    First promotions and promotions without a baseline do no comparison, so
    their test scores are None. The caller holds the per-model promotion lock.
    """
    import mlflow

    direction = user_cfg.metric.direction
    margin = user_cfg.promotion_margin
    challenger_row = pick_challenger(rows, direction)
    challenger_cfg = dict(challenger_row.config)

    def train_length(cfg: dict[str, Any]) -> int:
        return determine_training_length(
            cfg, data, rows,
            fixed_params=user_cfg.fixed_params,
            metric_name=user_cfg.metric.name,
            num_boost_round=user_cfg.num_boost_round,
            early_stopping_rounds=user_cfg.early_stopping_rounds,
            seed=settings.seed,
        )

    features = data.features
    y_test = data.test[data.target_col]

    def test_score(booster: lgb.Booster) -> float:
        pred = booster.predict(data.test[features])
        return score_metric(user_cfg.metric.name, y_test, pred)

    challenger_test: float | None = None
    champion_test: float | None = None

    champion = get_champion(client, model_name)
    if champion is None:
        decision = DECISION_FIRST
        length = train_length(challenger_cfg)
        winner_cfg = challenger_cfg
        winner_booster = refit(
            winner_cfg, data, fixed_params=user_cfg.fixed_params,
            metric_name=user_cfg.metric.name, length=length, seed=settings.seed,
        )
        challenger_test = test_score(winner_booster)
    else:
        ok, filled, offending = check_champion_runnable(
            champion.config, space, settings.policy
        )
        if not ok:
            if not settings.allow_no_baseline:
                raise _not_runnable_error(champion, offending, space,
                                          settings.policy)
            decision = DECISION_NO_BASELINE
            length = train_length(challenger_cfg)
            winner_cfg = challenger_cfg
            winner_booster = refit(
                winner_cfg, data, fixed_params=user_cfg.fixed_params,
                metric_name=user_cfg.metric.name, length=length,
                seed=settings.seed,
            )
            challenger_test = test_score(winner_booster)
        else:
            chal_length = train_length(challenger_cfg)
            chal_booster = refit(
                challenger_cfg, data, fixed_params=user_cfg.fixed_params,
                metric_name=user_cfg.metric.name, length=chal_length,
                seed=settings.seed,
            )
            champ_length = train_length(filled)
            champ_booster = refit(
                filled, data, fixed_params=user_cfg.fixed_params,
                metric_name=user_cfg.metric.name, length=champ_length,
                seed=settings.seed,
            )
            challenger_test = test_score(chal_booster)
            champion_test = test_score(champ_booster)
            if beats(challenger_test, champion_test, margin, direction):
                decision = DECISION_CHALLENGER
                length = chal_length
                winner_cfg = challenger_cfg
                winner_booster = chal_booster
            else:
                decision = DECISION_RETAINED
                length = champ_length
                winner_cfg = filled
                winner_booster = champ_booster

    # Log the winner's refit model on the parent run and register it. The
    # model is saved and uploaded as artifacts rather than logged inside an
    # mlflow.start_run block, because start_run marks the parent FINISHED on
    # exit — mid-promotion, before registration, tags and the alias move.
    # All version metadata is written before the champion alias moves, so a
    # metadata failure leaves the previous champion selected.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        mlflow.lightgbm.save_model(winner_booster, tmp)
        client.log_artifacts(parent_run_id, tmp, artifact_path="model")
    model_uri = f"runs:/{parent_run_id}/model"
    registered = mlflow.register_model(
        model_uri, model_name, tags={"session_id": parent_run_id}
    )
    version = registered.version
    client.set_model_version_tag(model_name, version, "config",
                                 json.dumps(winner_cfg, sort_keys=True))
    client.set_model_version_tag(model_name, version, "data_version", data.version)
    client.set_model_version_tag(model_name, version, "session_id", parent_run_id)
    client.set_model_version_tag(model_name, version, "challenger_test_score",
                                 str(challenger_test))
    client.set_model_version_tag(model_name, version, "champion_test_score",
                                 str(champion_test))
    client.set_model_version_tag(model_name, version, "decision", decision)

    client.log_param(parent_run_id, "promotion_decision", decision)
    client.log_param(parent_run_id, "challenger_test_score",
                     "null" if challenger_test is None else challenger_test)
    client.log_param(parent_run_id, "champion_test_score",
                     "null" if champion_test is None else champion_test)
    client.log_param(parent_run_id, "promotion_margin", margin)
    client.log_param(parent_run_id, "champion_version", version)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)

    return PromotionOutcome(
        decision=decision,
        challenger_test=challenger_test,
        champion_test=champion_test,
        margin=margin,
        champion_version=version,
        config=winner_cfg,
        training_length=length,
    )


def run(
    client: Any,
    *,
    parent_run_id: str,
    model_name: str,
    rows: list[TrialRow],
    data: PreparedData,
    user_cfg: Any,
    space: Space,
    settings: Any,
) -> PromotionOutcome:
    """Compare and publish atomically with respect to other local sessions."""
    with _promotion_lock(model_name):
        return _run_unlocked(
            client,
            parent_run_id=parent_run_id,
            model_name=model_name,
            rows=rows,
            data=data,
            user_cfg=user_cfg,
            space=space,
            settings=settings,
        )
