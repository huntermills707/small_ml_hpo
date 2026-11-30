"""Builds the Ray Tune Tuner for each mode (searcher, scheduler).

Design D3: one Optuna searcher for fresh and warm. Enqueued seed trials count
toward TPE's random-startup threshold, so ``n_startup_trials = len(seeds) + m``
yields seeds first, then ``m`` random trials, then TPE. ``constant_liar`` keeps
TPE useful under concurrency.

Design D4: greedy uses a fixed list and FIFO scheduling — exactly the seeds,
nothing else, never pruned.

Ray 2.60 note: do not read trial outcomes from ``Result.metrics`` (the
in-memory ``trial.last_result``): when ASHA stops a trial via ``SystemExit``
inside ``tune.report``, that dict is the raw per-round report without Ray's
enrichment. Instead ``run_tuning`` attaches a driver-side ``TrialRecorder``
callback that sees every reported result as it streams in, and outcomes are
classified from that record (see :meth:`TrialRecord.outcome`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from ray import tune
from optuna.samplers import TPESampler

from hpo_template import config as config_mod
from hpo_template.config import SessionSettings, UserConfig
from hpo_template.data import PreparedData
from hpo_template.seeds import Candidate
from hpo_template.space import Space, to_tune
from hpo_template.trainable import lightgbm_trial

OUTCOME_COMPLETED = "completed"
OUTCOME_PRUNED = "pruned"
OUTCOME_FAILED = "failed"


@dataclass
class TrialRecord:
    """Driver-side record of one trial: config plus every reported result."""

    trial_id: str
    number: int  # position in trial-start order (proposal order at concurrency 1)
    config: dict[str, Any]
    results: list[dict[str, Any]] = field(default_factory=list)
    error: bool = False

    @property
    def last(self) -> dict[str, Any]:
        return self.results[-1] if self.results else {}

    @property
    def training_iteration(self) -> int:
        # The trainable's final report is an extra report call, which Ray
        # counts as one more training_iteration; the explicit boosting_rounds
        # field carries the true round count. Pruned trials have no final
        # report (the session is torn down), so fall back to the counter.
        for result in reversed(self.results):
            if "boosting_rounds" in result:
                return int(result["boosting_rounds"])
        for result in reversed(self.results):
            if "training_iteration" in result:
                return int(result["training_iteration"])
        return 0

    @property
    def best_iteration(self) -> int | None:
        """LightGBM's best round (early-stopping bookkeeping), if reported."""
        for result in reversed(self.results):
            if "best_iteration" in result:
                return int(result["best_iteration"])
        return None

    def metric_value(self, metric_name: str) -> float | None:
        for result in reversed(self.results):
            if metric_name in result:
                return float(result[metric_name])
        return None

    def outcome(self, num_boost_round: int) -> str:
        """completed / pruned / failed, classified from the recorded stream.

        A landed final report carries an explicit outcome; otherwise an errored
        trial failed, and a trial that stopped short of the full budget was
        pruned by ASHA (its final report was swallowed by the torn-down
        session — see trainable.py).
        """
        for result in reversed(self.results):
            if result.get("outcome") in (OUTCOME_COMPLETED, OUTCOME_PRUNED):
                return result["outcome"]
        if self.error:
            return OUTCOME_FAILED
        iteration = self.training_iteration
        return OUTCOME_COMPLETED if iteration >= num_boost_round else OUTCOME_PRUNED


class TrialRecorder(tune.Callback):
    """Records every trial's config and results, in trial-start order."""

    def __init__(self) -> None:
        self.records: list[TrialRecord] = []
        self._by_id: dict[str, TrialRecord] = {}

    def _record(self, trial: Any) -> TrialRecord:
        trial_id = str(trial.trial_id)
        rec = self._by_id.get(trial_id)
        if rec is None:
            rec = TrialRecord(
                trial_id=trial_id,
                number=len(self.records),
                config=dict(trial.config),
            )
            self.records.append(rec)
            self._by_id[trial_id] = rec
        return rec

    def on_trial_start(self, iteration: int, trials: Any, trial: Any, **info: Any) -> None:
        self._record(trial)

    def on_trial_result(self, iteration: int, trials: Any, trial: Any,
                        result: dict[str, Any], **info: Any) -> None:
        self._record(trial).results.append(dict(result))

    def on_trial_error(self, iteration: int, trials: Any, trial: Any, **info: Any) -> None:
        self._record(trial).error = True

    def on_trial_complete(self, iteration: int, trials: Any, trial: Any, **info: Any) -> None:
        pass


class _StartupTPESampler(TPESampler):
    """TPE whose random startup is counted in PROPOSALS, not completions.

    Optuna 5.x's ``n_startup_trials`` counts completed/pruned trials, so at
    concurrency K up to K-1 extra random proposals slip in after the seeds —
    violating the hpo-modes ordering (seeds, then ``m`` random, then guided).
    Trial numbers are assigned at ``ask()`` time, i.e. in proposal order, and
    enqueued seeds receive the first numbers; so sampling randomly while
    ``trial.number < len(seeds) + m`` gives exactly the spec's boundary
    (design D3's documented fallback). The parent threshold is 0 so its own
    completion-based check never re-randomizes after the startup window; TPE
    with very few completions degrades gracefully to prior sampling.
    """

    def __init__(self, *args: Any, startup_proposals: int, **kwargs: Any):
        kwargs.setdefault("n_startup_trials", 0)
        super().__init__(*args, **kwargs)
        self._startup_proposals = startup_proposals

    def sample_relative(self, study: Any, trial: Any,
                        search_space: dict[str, Any]) -> dict[str, Any]:
        if search_space == {}:
            return {}
        if trial.number < self._startup_proposals:
            return {}
        return super().sample_relative(study, trial, search_space)

    def sample_independent(self, study: Any, trial: Any, param_name: str,
                           param_distribution: Any) -> Any:
        if trial.number < self._startup_proposals:
            return self._random_sampler.sample_independent(
                study, trial, param_name, param_distribution
            )
        return super().sample_independent(study, trial, param_name,
                                          param_distribution)


def build_searcher(
    space: Space,
    metric: str,
    mode: str,
    seeds: list[Candidate],
    m: int,
    seed: int,
):
    """Optuna TPE searcher; seeds are enqueued ahead of the random startup.

    D3: the first len(seeds) proposals are the enqueued seeds, the next ``m``
    are random, and guided search begins after that — in proposal order (see
    _StartupTPESampler for why the stock startup counting is not used).
    """
    from ray.tune.search.optuna import OptunaSearch

    return OptunaSearch(
        space=to_tune(space),
        metric=metric,
        mode=mode,
        points_to_evaluate=[dict(c.config) for c in seeds],
        sampler=_StartupTPESampler(
            startup_proposals=len(seeds) + m,
            seed=seed,
            constant_liar=True,
        ),
    )


def build_scheduler(
    mode: str,
    num_boost_round: int,
    grace_period: int = config_mod.DEFAULT_GRACE_PERIOD,
    reduction_factor: int = config_mod.DEFAULT_REDUCTION_FACTOR,
):
    """ASHA for fresh/warm; FIFO (never prunes) for greedy."""
    from ray.tune.schedulers import ASHAScheduler, FIFOScheduler

    if mode == "greedy":
        return FIFOScheduler()
    return ASHAScheduler(
        time_attr="training_iteration",
        max_t=num_boost_round,
        grace_period=grace_period,
        reduction_factor=reduction_factor,
    )


def _with_recorder(run_config: Any | None, recorder: TrialRecorder) -> Any:
    from ray import tune

    callbacks = list((run_config.callbacks if run_config else None) or []) + [recorder]
    if run_config is None:
        return tune.RunConfig(verbose=0, callbacks=callbacks)
    return dataclasses.replace(run_config, callbacks=callbacks)


def run_tuning(
    mode: str,
    user_cfg: UserConfig,
    prepared: PreparedData,
    settings: SessionSettings,
    seeds: list[Candidate],
    max_concurrent: int = config_mod.DEFAULT_MAX_CONCURRENT,
    grace_period: int = config_mod.DEFAULT_GRACE_PERIOD,
    reduction_factor: int = config_mod.DEFAULT_REDUCTION_FACTOR,
    run_config: Any | None = None,
) -> tuple[Any, TrialRecorder]:
    """Build and run the Tuner for one session.

    Returns ``(result_grid, recorder)``; prefer the recorder's TrialRecords
    over the grid for configs, metrics, training lengths and outcomes.
    """
    from ray import tune
    from ray.tune.search import ConcurrencyLimiter
    from ray.tune.search.basic_variant import BasicVariantGenerator

    recorder = TrialRecorder()
    run_config = _with_recorder(run_config, recorder)

    trainable = tune.with_parameters(
        lightgbm_trial,
        data=prepared,
        fixed_params=user_cfg.fixed_params,
        metric_name=user_cfg.metric.name,
        direction=user_cfg.metric.direction,
        num_boost_round=user_cfg.num_boost_round,
        early_stopping_rounds=user_cfg.early_stopping_rounds,
        seed=settings.seed,
    )

    if mode == "greedy":
        # Exactly the seed configs, FIFO, no pruning (design D4).
        search_alg = BasicVariantGenerator(
            points_to_evaluate=[dict(c.config) for c in seeds],
            max_concurrent=max_concurrent,
        )
        num_samples = len(seeds)
        param_space = to_tune(user_cfg.space)
    else:
        # OptunaSearch carries the converted space itself; Ray 2.60 rejects
        # an unresolved Tuner param_space alongside a searcher-owned space.
        search_alg = ConcurrencyLimiter(
            build_searcher(
                user_cfg.space,
                user_cfg.metric.name,
                user_cfg.metric.mode,
                seeds,
                settings.m,
                settings.seed,
            ),
            max_concurrent=max_concurrent,
        )
        num_samples = settings.budget
        param_space = None

    tuner = tune.Tuner(
        trainable,
        param_space=param_space,
        tune_config=tune.TuneConfig(
            search_alg=search_alg,
            scheduler=build_scheduler(mode, user_cfg.num_boost_round,
                                      grace_period, reduction_factor),
            num_samples=num_samples,
            metric=user_cfg.metric.name,
            mode=user_cfg.metric.mode,
        ),
        run_config=run_config,
    )
    return tuner.fit(), recorder
