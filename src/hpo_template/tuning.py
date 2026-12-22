"""Builds the Ray Tune Tuner for each mode (searcher, scheduler).

Design D3: one Optuna searcher for fresh and warm, taking the Optuna
distributions directly. Enqueued seed trials count toward TPE's
random-startup threshold, so ``startup_proposals = len(seeds) + m`` yields
seeds first, then ``m`` random trials, then TPE. ``constant_liar`` keeps TPE
useful under concurrency. The tune metric is ``"score"`` with ``mode="max"``
because scikit-learn scorers are greater-is-better.

Design D4: greedy uses a fixed list and FIFO scheduling — exactly the seeds,
nothing else, never pruned. ASHA runs only when pruning is enabled and the
session is not greedy; ``max_iter`` is ASHA's step budget (``max_t``).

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

import cloudpickle
from optuna.distributions import BaseDistribution
from optuna.samplers import TPESampler
from ray import tune
from ray.tune.search import Searcher
from ray.tune.search.optuna import OptunaSearch

from hpo_template.seeds import Candidate
from hpo_template.trainable import run_trial

OUTCOME_COMPLETED = "completed"
OUTCOME_PRUNED = "pruned"
OUTCOME_FAILED = "failed"

DEFAULT_GRACE_PERIOD = 10
DEFAULT_REDUCTION_FACTOR = 3
DEFAULT_MAX_CONCURRENT = 4


@dataclass(frozen=True)
class PruningSettings:
    """The holdout search's resolved ASHA settings for one session.

    Resolved once at ``fit`` and stored on the fitted search, so nothing
    after resolution reads the constructor parameters (a later
    ``set_params`` cannot change what the session recorded or promoted).
    """

    enabled: bool
    max_iter: int
    grace_period: int
    reduction_factor: int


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
    def steps(self) -> int | None:
        """Steps trained, for stepwise trials; None for single-fit trials.

        The trainable's final report is an extra report call, which Ray
        counts as one more training_iteration; the explicit ``steps`` field
        carries the true step count. Pruned trials have no final report (the
        session is torn down), but their per-step reports carry ``steps``.
        """
        for result in reversed(self.results):
            if "steps" in result:
                return int(result["steps"])
        return None

    @property
    def best_step(self) -> int | None:
        """Best validation step (early-stopping bookkeeping), if reported."""
        for result in reversed(self.results):
            if "best_step" in result:
                return int(result["best_step"])
        return None

    def latest_devices(self) -> dict[str, str] | None:
        """The effective devices of the last report that carried them, or
        None for a trial that never reported any (design D9)."""
        for result in reversed(self.results):
            if "devices" in result:
                return dict(result["devices"])
        return None

    def latest_snapshot(self) -> dict[str, Any] | None:
        """The effective-thread snapshot of the last report that carried
        one (design D7). A pruned step-wise trial's last landed step
        report carries it, so no post-pruning report is needed."""
        for result in reversed(self.results):
            if "threads" in result:
                return dict(result["threads"])
        return None

    @property
    def split_scores(self) -> list[float]:
        for result in reversed(self.results):
            if "split_scores" in result:
                return [float(s) for s in result["split_scores"]]
        value = self.metric_value("score")
        return [] if value is None else [value]

    @property
    def split_train_scores(self) -> list[float]:
        for result in reversed(self.results):
            if "split_train_scores" in result:
                return [float(s) for s in result["split_train_scores"]]
        return []

    def metric_value(self, metric_name: str = "score") -> float | None:
        for result in reversed(self.results):
            if metric_name in result:
                return float(result[metric_name])
        return None

    def outcome(self, max_iter: int | None) -> str:
        """completed / pruned / failed, classified from the recorded stream.

        A landed final report carries an explicit outcome; otherwise an
        errored trial failed, and a trial that stopped short of the full
        step budget was pruned by ASHA (its final report was swallowed by
        the torn-down session — see trainable.py). A stepwise trial whose
        best step never advanced past 0 never produced a usable score, so
        it is failed however far it ran.

        ``max_iter`` is None for sessions without a step budget in effect
        (cross-validation, or pruning disabled): every such trial lands an
        explicit outcome or an error, so one that did neither was cut off
        before its final report (e.g. an interrupted run returning partial
        results) and is failed rather than compared against a budget.
        """
        for result in reversed(self.results):
            if result.get("outcome") in (
                OUTCOME_COMPLETED, OUTCOME_PRUNED, OUTCOME_FAILED
            ):
                return result["outcome"]
        if self.error:
            return OUTCOME_FAILED
        if self.best_step == 0 and any(
            "best_step" in r for r in self.results
        ):
            return OUTCOME_FAILED
        if max_iter is None:
            return OUTCOME_FAILED
        steps = self.steps
        return (
            OUTCOME_COMPLETED
            if steps is not None and steps >= max_iter
            else OUTCOME_PRUNED
        )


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


class _FailureFilteringOptunaSearch(OptunaSearch):
    """Keep failed trials' placeholder scores out of TPE observations."""

    def on_trial_complete(
        self, trial_id: str, result: dict | None = None, error: bool = False
    ) -> None:
        if result and result.get("outcome") == OUTCOME_FAILED:
            result = dict(result)
            result.pop("score", None)
            error = True
        super().on_trial_complete(trial_id, result, error=error)


def build_searcher(
    distributions: dict[str, BaseDistribution],
    seeds: list[Candidate],
    m: int,
    seed: int,
):
    """Optuna TPE searcher; seeds are enqueued ahead of the random startup.

    D3: the first len(seeds) proposals are the enqueued seeds, the next ``m``
    are random, and guided search begins after that — in proposal order (see
    _StartupTPESampler for why the stock startup counting is not used).
    """
    return _FailureFilteringOptunaSearch(
        space=dict(distributions),
        metric="score",
        mode="max",
        points_to_evaluate=[dict(c.config) for c in seeds],
        sampler=_StartupTPESampler(
            startup_proposals=len(seeds) + m,
            seed=seed,
            constant_liar=True,
        ),
    )


def build_scheduler(
    mode_run: str,
    enable_pruning: bool,
    max_iter: int | None,
    grace_period: int = DEFAULT_GRACE_PERIOD,
    reduction_factor: int = DEFAULT_REDUCTION_FACTOR,
):
    """ASHA when pruning is enabled outside greedy; FIFO otherwise.

    ``max_iter=None`` (a session without a step budget, i.e. every
    cross-validation session) always gives FIFO.
    """
    from ray.tune.schedulers import ASHAScheduler, FIFOScheduler

    if not enable_pruning or mode_run == "greedy" or max_iter is None:
        return FIFOScheduler()
    return ASHAScheduler(
        time_attr="training_iteration",
        max_t=max_iter,
        grace_period=grace_period,
        reduction_factor=reduction_factor,
    )


class FixedConfigsSearcher(Searcher):
    """Proposes exactly the given configs, in order (greedy, design D4).

    Ray's variant generator would sample values for space keys a verbatim
    config does not set, and rejects config keys the space does not have;
    greedy configs are retrained exactly as recorded, so neither is
    acceptable. This minimal searcher sidesteps both.
    """

    def __init__(self, configs: list[dict[str, Any]]):
        super().__init__()
        self._configs = [dict(c) for c in configs]
        self._next = 0

    def suggest(self, trial_id: Any = None):
        if self._next >= len(self._configs):
            return Searcher.FINISHED
        config = self._configs[self._next]
        self._next += 1
        return dict(config)

    def on_trial_complete(self, trial_id: str, result: Any = None,
                          error: bool = False, **kwargs: Any) -> None:
        pass  # a fixed list has nothing to update


def _with_recorder(run_config: Any | None, recorder: TrialRecorder) -> Any:
    callbacks = list((run_config.callbacks if run_config else None) or []) + [recorder]
    if run_config is None:
        return tune.RunConfig(verbose=0, callbacks=callbacks)
    return dataclasses.replace(run_config, callbacks=callbacks)


def run_tuning(
    *,
    mode_run: str,
    estimator: Any,
    param_distributions: dict[str, BaseDistribution],
    X: Any,
    y: Any,
    folds: list,
    scorer: Any,
    n_trials: int,
    seeds: list[Candidate],
    n_startup_trials: int,
    sampler_seed: int,
    enable_pruning: bool,
    max_iter: int | None,
    grace_period: int = DEFAULT_GRACE_PERIOD,
    reduction_factor: int = DEFAULT_REDUCTION_FACTOR,
    max_concurrent_trials: int = DEFAULT_MAX_CONCURRENT,
    resources_per_trial: dict | None = None,
    return_train_score: bool = False,
    error_score: Any = None,
    run_config: Any | None = None,
    step_adapter: Any | None = None,
) -> tuple[Any, TrialRecorder]:
    """Build and run the Tuner for one session.

    Returns ``(result_grid, recorder)``; prefer the recorder's TrialRecords
    over the grid for configs, scores, training lengths and outcomes.
    """
    from ray.tune.search import ConcurrencyLimiter

    import numpy as np

    recorder = TrialRecorder()
    run_config = _with_recorder(run_config, recorder)
    if error_score == "raise":
        # A failing trial must stop the session quickly; Ray 2.60 defines
        # fail_fast on FailureConfig, and (see below) does not re-raise the
        # trial's exception, so the recorder is checked after the run too.
        from ray.tune import FailureConfig

        failure_config = run_config.failure_config or FailureConfig()
        run_config = dataclasses.replace(
            run_config,
            failure_config=dataclasses.replace(failure_config, fail_fast=True),
        )

    # Always reserve explicitly, so the default is 1 CPU per trial rather
    # than whatever Ray would infer (design D2's single-bundle placement).
    # The search estimator always passes its resolved dict; None is for
    # direct callers.
    resources = resources_per_trial or {"cpu": 1}
    # The estimator, the driver-resolved step adapter and the scorer travel
    # as cloudpickled bytes (design D7): every trial unpickles them AFTER
    # setting the thread environment variables, so libraries that size
    # their pools at import (torch, possibly pulled in by a custom scorer)
    # read the reservation. The bytes are still shared once through
    # tune.with_parameters; only the per-trial deserialisation point moves.
    estimator_payload = cloudpickle.dumps(estimator)
    scorer_payload = cloudpickle.dumps(scorer)
    adapter_payload = (cloudpickle.dumps(step_adapter)
                       if step_adapter is not None else None)
    trainable = tune.with_parameters(
        run_trial,
        estimator=estimator_payload,
        X=X,
        y=y,
        folds=folds,
        scorer=scorer_payload,
        max_iter=max_iter,
        stepwise=enable_pruning,
        step_adapter=adapter_payload,
        return_train_score=return_train_score,
        error_score=np.nan if error_score is None else error_score,
        trial_cpus=resources["cpu"],
        trial_gpus=resources.get("gpu", 0),
    )
    trainable = tune.with_resources(trainable, resources)

    if mode_run == "greedy":
        # Exactly the seed configs, FIFO, no pruning (design D4).
        search_alg = ConcurrencyLimiter(
            FixedConfigsSearcher([dict(c.config) for c in seeds]),
            max_concurrent=max_concurrent_trials,
        )
        num_samples = len(seeds)
        param_space: dict | None = {}
    else:
        # OptunaSearch carries the space itself; Ray 2.60 rejects an
        # unresolved Tuner param_space alongside a searcher-owned space.
        search_alg = ConcurrencyLimiter(
            build_searcher(param_distributions, seeds, n_startup_trials,
                           sampler_seed),
            max_concurrent=max_concurrent_trials,
        )
        num_samples = n_trials
        param_space = None

    tuner = tune.Tuner(
        trainable,
        param_space=param_space,
        tune_config=tune.TuneConfig(
            search_alg=search_alg,
            scheduler=build_scheduler(mode_run, enable_pruning, max_iter,
                                      grace_period, reduction_factor),
            num_samples=num_samples,
            metric="score",
            mode="max",
            # Fresh trial actors (design D7): a trial must never inherit an
            # already-imported torch or native thread pools sized by an
            # earlier trial in a reused actor.
            reuse_actors=False,
        ),
        run_config=run_config,
    )
    grid = tuner.fit()
    if error_score == "raise" and any(r.error for r in recorder.records):
        # Ray captures the trial's exception and does not re-raise it, even
        # with fail_fast; surface it as a session failure here, before any
        # best-trial selection happens in the caller.
        failed = [r.trial_id for r in recorder.records if r.error]
        raise RuntimeError(
            f"trial(s) {', '.join(failed)} failed with error_score='raise'"
        )
    return grid, recorder
