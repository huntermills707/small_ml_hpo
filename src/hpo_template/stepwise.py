"""StepwisePipeline: a pipeline whose final estimator can train step by step.

Step-wise support goes through a registry of *step adapters* (design D1):
every final estimator is matched to exactly one adapter, tried in a fixed
order — user-registered adapters first (most recent first), then the step
protocol on the estimator itself (``fit_step``/``get_step_limit``/
``get_step_patience``), then the built-in LightGBM and XGBoost adapters,
and finally the generic ``partial_fit`` fallback. A final estimator
matching nothing is reported as not step-wise.

``fit_steps`` runs on one training/validation split. It fits the
preprocessing steps once on the training rows, transforms both sides, then
trains the final estimator in steps through the resolved adapter,
reporting a validation score (computed with the session's real scorer)
after each step. A shared :class:`StepTracker` owns the best step, the
patience (counting strict improvements only, as the LightGBM path always
did) and the stop conditions — the estimator's own declared length, its
own patience, or the step budget (``max_steps``), whichever comes first —
so "one metric for validation and patience" holds for every adapter. The
estimator's parameters are left as configured: ``max_steps`` is the
pruning scheduler's budget, never an estimator setting.

``fit_with_length`` refits the final estimator for an exact number of
steps (the best step of a stepwise trial), used by the search's refit and
by promotion.

Adapters also place the estimator. ``prepare_trial`` runs in trials only and
resolves unset all-cores thread settings to the trial's CPU reservation.
``resolve_device`` returns the parameter settings that select a device; it is
used in sessions that reserve GPUs, both in the trials and for the models the
driver trains.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    clone,
    is_classifier,
)
from sklearn.pipeline import Pipeline

from hpo_template.devices import (
    is_gpu_value,
    move_torch_state_to_cpu,
    restore_params,
)

# LightGBM parameter names (and aliases) that configure early-stopping patience.
EARLY_STOPPING_KEYS = (
    "early_stopping_rounds",
    "early_stopping_round",
    "early_stopping",
    "n_iter_no_change",
)

# LightGBM parameter aliases for the boosting-round count, in its precedence
# order. These take precedence over n_estimators, so fit_with_length must clear
# them for the requested length to control training.
ITER_COUNT_ALIASES = (
    "num_iterations", "n_iter", "nrounds", "max_iter", "num_tree",
    "num_round", "num_trees", "num_rounds", "num_iteration",
    "num_boost_round",
)


@dataclass
class StepwiseResult:
    """Outcome of a stepwise training run."""

    steps: int  # steps actually trained
    best_step: int  # step with the best validation score
    best_score: float


class StepTracker:
    """Owns the best step, patience and per-step reporting for one run.

    Adapters call :meth:`report` after each step with the 1-based step
    number and that step's validation score; it returns True when training
    should stop. Patience counts only strict improvements (matching the
    original LightGBM path); NaN scores never improve, so an all-NaN run
    keeps ``best_step`` 0.
    """

    def __init__(
        self,
        *,
        max_steps: int,
        on_step: Callable[[int, float, int], None],
        patience: int | None = None,
        declared_length: int | None = None,
        on_model: Callable[[Any], None] | None = None,
    ) -> None:
        self.on_model = on_model
        self.max_steps = int(max_steps)
        self.on_step = on_step
        self.patience = patience
        self.declared_length = declared_length
        self.steps = 0
        self.best_step = 0
        self.best_score = float("-inf")
        self.since_best = 0

    def report(self, step: int, score: float, model: Any = None) -> bool:
        """Record one step; return True when training must stop.

        ``model`` is the library's in-training model, passed by adapters
        whose estimator exposes it only once training has ended.
        """
        if model is not None and self.on_model is not None:
            self.on_model(model)
        score = float(score)
        if score > self.best_score:
            self.best_score = score
            self.best_step = step
            self.since_best = 0
        else:
            self.since_best += 1
        self.steps = step
        self.on_step(step, score, self.best_step)
        return (
            step >= self.max_steps
            or (self.declared_length is not None
                and step >= self.declared_length)
            or (self.patience is not None
                and self.since_best >= self.patience)
        )


# --- step adapters (designs D1, D3) -------------------------------------------------


class StepAdapter:
    """The extension point that makes a final estimator step-wise.

    Adapters are matched to a final estimator by :meth:`matches`; the
    registry tries them in a fixed order (see :func:`resolve_step_adapter`).
    Adapters are normally stateless module-level instances so they pickle
    by reference — a user adapter must live in an importable module to
    reach trial workers.
    """

    #: the adapter name, recorded on the session's parent run
    name: str = "step-adapter"
    #: the bare name of the final estimator's length parameter, for the
    #: boosting adapters only; None means the declared length is always
    #: treated as fixed (design D8)
    length_param: str | None = None

    def matches(self, final: Any) -> bool:
        raise NotImplementedError

    def declared_length(self, final: Any) -> int | None:
        """The estimator's own configured training length, or None."""
        return None

    def patience(self, final: Any) -> int | None:
        """The estimator's own patience, or None."""
        return None

    def fit_steps(
        self,
        pipe: "StepwisePipeline",
        final: Any,
        Xt: Any,
        y: Any,
        X_val: Any,
        y_val: Any,
        *,
        scorer: Callable[[Any, Any, Any], float],
        tracker: StepTracker,
    ) -> None:
        """Train ``final`` step by step on the transformed training rows.

        The adapter reports every step through ``tracker``; ``Xt`` is the
        training data transformed by the fitted preprocessing chain, while
        ``X_val``/``y_val`` are the raw validation rows (views transform
        them themselves; loop adapters are scored through ``pipe``, which
        transforms them via the pipeline's own ``predict`` path).
        """
        raise NotImplementedError

    def fit_with_length(self, final: Any, Xt: Any, y: Any,
                        n_steps: int) -> Any:
        """Train ``final`` (a fresh clone) for exactly ``n_steps`` steps."""
        raise NotImplementedError

    def prepare_trial(self, final: Any, resources: dict[str, Any]) -> None:
        """Prepare the trial's own clone before training, given the trial's
        reserved resources: ``{"cpu": int, "gpu": int | float}``. Applies to
        the trial clone only: the recorded config, the best estimator's
        refit and promotion refits are never touched."""

    def resolve_device(self, final: Any, gpu: bool) -> dict[str, Any]:
        """Parameter settings that place ``final``, given whether a GPU is
        available; empty to leave it as configured.

        Called only in sessions that reserve GPUs. The system applies the
        settings to a clone, and they must decide the device on their own so
        that further clones keep it. Must not change ``final``; explicit
        settings should win, except a GPU setting when there is no GPU.
        """
        return {}

    def resolves_device(self, final: Any) -> bool:
        """Whether this adapter resolves devices for ``final`` at all."""
        return type(self).resolve_device is not StepAdapter.resolve_device

    def finalize_device(self, fitted: Any, configured: dict[str, Any]) -> None:
        """Restore ``configured`` (the values :meth:`resolve_device`
        replaced) on a model the driver has trained, leaving it usable for
        prediction."""
        restore_params(fitted, configured)


class CallbackStepAdapter(StepAdapter):
    """An adapter whose library runs the training loop (LightGBM, XGBoost).

    The adapter installs a callback, builds a view of the model at step i
    and passes the view to the scorer.
    """


class LoopStepAdapter(StepAdapter):
    """An adapter that runs the loop itself on a fresh clone.

    Subclasses implement only :meth:`step`; the base loop calls one step,
    scores the pipeline itself after each step, and reports through the
    tracker. Exact-length refit means n step calls on a fresh clone.
    """

    #: name of the estimator method one step calls, when the subclass
    #: steps by calling a single estimator method (None for user-defined
    #: stepping); the conformance check counts these calls
    step_method: str | None = None

    def step(self, final: Any, Xt: Any, y: Any, *,
             first: bool, classes: np.ndarray | None) -> None:
        raise NotImplementedError

    def fit_steps(
        self,
        pipe: "StepwisePipeline",
        final: Any,
        Xt: Any,
        y: Any,
        X_val: Any,
        y_val: Any,
        *,
        scorer: Callable[[Any, Any, Any], float],
        tracker: StepTracker,
    ) -> None:
        # partial_fit (and protocol steps) continue from whatever state the
        # estimator holds, so stepwise training starts from an unfitted
        # clone of the final step installed into the pipeline, which is
        # what the scorer sees.
        fresh = pipe._install_fresh_final()
        classes = np.unique(y) if is_classifier(fresh) else None
        first = True
        while True:
            self.step(fresh, Xt, y, first=first, classes=classes)
            first = False
            score = float(scorer(pipe, X_val, y_val))
            if tracker.report(tracker.steps + 1, score):
                break

    def fit_with_length(self, final: Any, Xt: Any, y: Any,
                        n_steps: int) -> Any:
        classes = np.unique(y) if is_classifier(final) else None
        first = True
        for _ in range(int(n_steps)):
            self.step(final, Xt, y, first=first, classes=classes)
            first = False
        return final


# --- LightGBM views (kept names: tests import them) ---------------------------------


class _StepViewBase(BaseEstimator):
    """A fitted-estimator view of a LightGBM booster at one boosting round.

    Wraps the fitted preprocessing chain, the in-training booster and a
    round number, so any scikit-learn scorer can score the model as of
    that round.
    """

    def __init__(self, pre: Pipeline | None, booster: Any, iteration: int,
                 classes: np.ndarray | None = None):
        self.pre = pre
        self.booster = booster
        self.iteration = iteration
        self.classes = classes

    def _transform(self, X: Any) -> Any:
        return X if self.pre is None else self.pre.transform(X)

    def _raw(self, X: Any, raw_score: bool = False) -> Any:
        return self.booster.predict(
            self._transform(X),
            num_iteration=self.iteration,
            raw_score=raw_score,
            num_threads=self.booster.params.get("num_threads"),
        )


class _StepViewRegressor(RegressorMixin, _StepViewBase):
    def predict(self, X: Any) -> np.ndarray:
        return self._raw(X)


class _StepViewClassifier(ClassifierMixin, _StepViewBase):
    def __init__(self, pre: Pipeline | None, booster: Any, iteration: int,
                 classes: np.ndarray | None = None, raw_output: bool = False):
        super().__init__(pre, booster, iteration, classes)
        self.classes_ = classes
        self.raw_output = raw_output

    def decision_function(self, X: Any) -> np.ndarray:
        # Raw margins, matching LGBMClassifier.decision_function, so scorers
        # that prefer decision_function (e.g. roc_auc) behave exactly as they
        # do on a fully fitted classifier at this round.
        return self._raw(X, raw_score=True)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self._raw(X)
        if self.raw_output:
            # With a callable objective, LGBMClassifier cannot compute
            # probabilities and returns raw scores from predict_proba;
            # the view matches that.
            return raw
        if self.classes_ is not None and len(self.classes_) == 2:
            # The booster returns the positive-class probability only.
            return np.column_stack((1.0 - raw, raw))
        return raw

    def predict(self, X: Any) -> np.ndarray:
        if self.raw_output:
            # LGBMClassifier.predict also returns raw scores with a
            # callable objective.
            return self._raw(X)
        if self.classes_ is not None and len(self.classes_) == 1:
            return np.repeat(self.classes_[0], len(X))
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# --- XGBoost views ------------------------------------------------------------------


class _XGBStepViewBase(BaseEstimator):
    """A fitted-estimator view of an XGBoost booster at one boosting round.

    Built on the public ``booster.inplace_predict(iteration_range=...)``:
    the view equals the fully fitted scikit-learn estimator predicting
    with its first ``iteration`` rounds.
    """

    def __init__(self, pre: Pipeline | None, booster: Any, iteration: int,
                 classes: np.ndarray | None = None, missing: float = np.nan):
        self.pre = pre
        self.booster = booster
        self.iteration = iteration
        self.classes = classes
        self.missing = missing

    def _transform(self, X: Any) -> Any:
        return X if self.pre is None else self.pre.transform(X)

    def _raw(self, X: Any, predict_type: str = "value") -> Any:
        return self.booster.inplace_predict(
            self._transform(X), iteration_range=(0, self.iteration),
            missing=self.missing, predict_type=predict_type,
        )


class _XGBStepViewRegressor(RegressorMixin, _XGBStepViewBase):
    def predict(self, X: Any) -> np.ndarray:
        return self._raw(X)


class _XGBStepViewClassifier(ClassifierMixin, _XGBStepViewBase):
    def __init__(self, pre: Pipeline | None, booster: Any, iteration: int,
                 classes: np.ndarray | None = None, missing: float = np.nan,
                 objective: str | None = None):
        super().__init__(pre, booster, iteration, classes, missing)
        self.classes_ = classes
        self.objective = objective

    def predict_proba(self, X: Any) -> np.ndarray:
        predict_type = ("margin" if self.objective == "multi:softmax"
                        else "value")
        raw = np.asarray(self._raw(X, predict_type=predict_type))
        if self.objective == "multi:softmax":
            exp = np.exp(raw - np.max(raw, axis=1, keepdims=True))
            return exp / np.sum(exp, axis=1, keepdims=True)
        if self.classes_ is not None and len(self.classes_) == 2:
            # The booster returns the positive-class probability only.
            return np.column_stack((1.0 - raw, raw))
        return raw

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


# --- shared helpers -----------------------------------------------------------------


def _early_stopping_patience(final: Any) -> int | None:
    """Patience from the final estimator's LightGBM early-stopping setting.

    Zero or negative values mean disabled, as in LightGBM itself.
    """
    params = final.get_params()
    for key in EARLY_STOPPING_KEYS:
        value = params.get(key)
        if value is not None:
            return int(value) if int(value) > 0 else None
    return None


def _suppress_params(final: Any, keys: tuple) -> Callable[[], None]:
    """Temporarily remove parameters, returning a restore callable.

    LightGBM aliases given as extra kwargs live in ``_other_params`` and are
    passed through verbatim (``None`` is not dropped), so they must be
    popped; explicit init params are set to ``None`` instead.
    """
    other = getattr(final, "_other_params", None)
    saved_other: dict[str, Any] = {}
    saved_explicit: dict[str, Any] = {}
    params = final.get_params()
    for key in keys:
        if other is not None and key in other:
            saved_other[key] = other.pop(key)
        elif params.get(key) is not None:
            saved_explicit[key] = params[key]
            final.set_params(**{key: None})

    def restore() -> None:
        if other is not None:
            other.update(saved_other)
        for key, value in saved_explicit.items():
            final.set_params(**{key: value})

    return restore


def _skorch_rejection(final: Any) -> str | None:
    """Message when ``final`` is a plain skorch net (design D6).

    Checks ``sys.modules`` first so skorch is never imported just to
    perform the check. A step-protocol subclass is matched by the protocol
    adapter earlier, so this guard only ever sees unmodified nets.
    """
    module = sys.modules.get("skorch")
    if module is None:
        return None
    neural_net = getattr(module, "NeuralNet", None)
    if neural_net is None or not isinstance(final, neural_net):
        return None
    return (
        f"final estimator '{type(final).__name__}' is a skorch net whose "
        "partial_fit trains max_epochs epochs per call, so it cannot train "
        "step by step; use the step-protocol recipe in recipes/skorch_step.py "
        "instead (subclass NeuralNet with fit_step, one epoch per step), or "
        "fit with enable_pruning=False"
    )


def not_stepwise_message(final: Any) -> str:
    """The error naming a final estimator that cannot train step by step."""
    skorch_message = _skorch_rejection(final)
    if skorch_message is not None:
        return skorch_message
    return (
        f"final estimator '{type(final).__name__}' cannot train step by "
        "step; supported finals are LightGBM and XGBoost scikit-learn "
        "estimators, estimators implementing the step protocol (fit_step), "
        "and estimators with partial_fit — or register a step adapter for "
        "the estimator with hpo_template.stepwise.register_step_adapter "
        "(adapters must be importable), or fit with enable_pruning=False"
    )


# --- the built-in adapters ------------------------------------------------------------


class _LightGBMAdapter(CallbackStepAdapter):
    name = "lightgbm"
    length_param = "n_estimators"

    def matches(self, final: Any) -> bool:
        try:
            from lightgbm import LGBMModel
        except ImportError:
            return False
        return isinstance(final, LGBMModel)

    def declared_length(self, final: Any) -> int | None:
        params = final.get_params()
        for key in ITER_COUNT_ALIASES:
            value = params.get(key)
            if value is not None:
                return int(value)
        value = params.get("n_estimators")
        return None if value is None else int(value)

    def patience(self, final: Any) -> int | None:
        return _early_stopping_patience(final)

    def fit_steps(
        self,
        pipe: "StepwisePipeline",
        final: Any,
        Xt: Any,
        y: Any,
        X_val: Any,
        y_val: Any,
        *,
        scorer: Callable[[Any, Any, Any], float],
        tracker: StepTracker,
    ) -> None:
        import lightgbm as lgb

        classifier = is_classifier(final)
        classes = np.unique(y) if classifier else None
        raw_output = callable(final.get_params().get("objective"))
        pre = pipe._fitted_pre()

        def view(booster: Any, iteration: int) -> _StepViewBase:
            cls = _StepViewClassifier if classifier else _StepViewRegressor
            if classifier:
                return cls(pre, booster, iteration, classes,
                           raw_output=raw_output)
            return cls(pre, booster, iteration, classes)

        def callback(env: Any) -> None:
            # The actual number of rounds trained: with no splittable
            # feature LightGBM can invoke the callback without adding a
            # tree, and the training length must count real rounds only.
            iteration = env.model.current_iteration()
            if iteration <= tracker.steps:
                return  # no new round since the last report
            # The view transforms the raw validation rows through the
            # fitted preprocessing chain, so any scorer works directly.
            score = float(scorer(view(env.model, iteration), X_val, y_val))
            if tracker.report(iteration, score):
                # EarlyStopException unwinds LightGBM's training loop
                # cleanly; the booster is left at its best iteration.
                raise lgb.callback.EarlyStopException(
                    tracker.best_step - 1, []
                )

        # The estimator's own parameters are left as configured (a fixed or
        # searched n_estimators is honored); only the wrapper's automatic
        # early-stopping callback is disabled for the duration, because
        # patience here is measured on the scorer value instead.
        restore = _suppress_params(final, EARLY_STOPPING_KEYS)
        try:
            final.fit(Xt, y, callbacks=[callback])
        finally:
            restore()

    def fit_with_length(self, final: Any, Xt: Any, y: Any,
                        n_steps: int) -> Any:
        final.set_params(n_estimators=int(n_steps))
        params = final.get_params()
        other = getattr(final, "_other_params", {})
        for key in ITER_COUNT_ALIASES:
            if key in other:
                other.pop(key)
            elif params.get(key) is not None:
                final.set_params(**{key: None})
        for key in EARLY_STOPPING_KEYS:
            if key in other:
                other.pop(key)
            elif final.get_params().get(key) is not None:
                final.set_params(**{key: None})
        final.fit(Xt, y)
        return final

    def prepare_trial(self, final: Any, resources: dict[str, Any]) -> None:
        from hpo_template.trainable import _resolve_trial_thread_settings

        _resolve_trial_thread_settings(final, int(resources["cpu"]))


class _XGBoostCallback:
    """The TrainingCallback that scores the in-training booster per round."""

    def __init__(self, view: Callable[[Any, int], Any],
                 scorer: Callable[[Any, Any, Any], float],
                 X_val: Any, y_val: Any, tracker: StepTracker) -> None:
        self._view = view
        self._scorer = scorer
        self._X_val = X_val
        self._y_val = y_val
        self._tracker = tracker

    def after_iteration(self, model: Any, epoch: int,
                        evals_log: Any) -> bool:
        iteration = epoch + 1  # rounds completed, 1-based like the tracker
        if iteration <= self._tracker.steps:
            return False  # no new round since the last report
        score = float(self._scorer(self._view(model, iteration),
                                   self._X_val, self._y_val))
        return self._tracker.report(iteration, score, model)


class _XGBoostAdapter(CallbackStepAdapter):
    name = "xgboost"
    length_param = "n_estimators"

    def matches(self, final: Any) -> bool:
        try:
            from xgboost import XGBModel
        except ImportError:
            return False
        return isinstance(final, XGBModel)

    def declared_length(self, final: Any) -> int | None:
        value = final.get_params().get("n_estimators")
        return None if value is None else int(value)

    def patience(self, final: Any) -> int | None:
        value = final.get_params().get("early_stopping_rounds")
        if value is None:
            return None
        value = int(value)
        # XGBoost itself treats 0 (or any non-positive value) as disabled
        # ("if early_stopping_rounds:"); a 0 here would otherwise stop the
        # trial after its first step, as the tracker's since_best >= 0.
        return value if value > 0 else None

    def fit_steps(
        self,
        pipe: "StepwisePipeline",
        final: Any,
        Xt: Any,
        y: Any,
        X_val: Any,
        y_val: Any,
        *,
        scorer: Callable[[Any, Any, Any], float],
        tracker: StepTracker,
    ) -> None:
        from xgboost.callback import TrainingCallback

        classifier = is_classifier(final)
        classes = np.unique(y) if classifier else None
        pre = pipe._fitted_pre()
        params = final.get_params()
        missing = params.get("missing", np.nan)

        def view(booster: Any, iteration: int) -> _XGBStepViewBase:
            if classifier:
                return _XGBStepViewClassifier(
                    pre, booster, iteration, classes, missing=missing,
                    objective=params.get("objective"),
                )
            return _XGBStepViewRegressor(
                pre, booster, iteration, classes, missing=missing,
            )

        callback = _XGBoostCallback(view, scorer, X_val, y_val, tracker)

        class _StepCallback(TrainingCallback):
            def after_iteration(self, model: Any, epoch: int,
                                evals_log: Any) -> bool:
                return callback.after_iteration(model, epoch, evals_log)

        # The estimator's own parameters are left as configured; only the
        # wrapper's own early stopping is disabled for the duration
        # (patience here is measured on the scorer value instead), and our
        # scoring callback is appended to any the user configured —
        # callbacks set through set_params are honoured.
        saved_callbacks = final.get_params().get("callbacks")
        saved_patience = final.get_params().get("early_stopping_rounds")
        existing = list(saved_callbacks) if saved_callbacks else []
        final.set_params(
            callbacks=[*existing, _StepCallback()],
            early_stopping_rounds=None,
        )
        try:
            final.fit(Xt, y)
        finally:
            final.set_params(callbacks=saved_callbacks,
                             early_stopping_rounds=saved_patience)

    def fit_with_length(self, final: Any, Xt: Any, y: Any,
                        n_steps: int) -> Any:
        final.set_params(n_estimators=int(n_steps),
                         early_stopping_rounds=None)
        final.fit(Xt, y)
        return final

    def prepare_trial(self, final: Any, resources: dict[str, Any]) -> None:
        # XGBoost's scikit-learn API turns n_jobs=None into an explicit
        # all-cores thread count, overriding the trial's thread limits, so
        # the unset value is resolved on the trial's clone only (explicit
        # settings always win, and the recorded config keeps n_jobs unset).
        if final.get_params().get("n_jobs") is None:
            final.set_params(n_jobs=int(resources["cpu"]))

    def resolve_device(self, final: Any, gpu: bool) -> dict[str, Any]:
        device = final.get_params().get("device")
        if gpu:
            return {"device": "cuda"} if device is None else {}
        return {"device": "cpu"} if is_gpu_value(device) else {}

    def finalize_device(self, fitted: Any, configured: dict[str, Any]) -> None:
        fitted.get_booster().set_param({"device": "cpu"})
        super().finalize_device(fitted, configured)


class _ProtocolAdapter(LoopStepAdapter):
    """The step protocol: fit_step / get_step_limit / get_step_patience /
    device_params."""

    name = "step-protocol"
    step_method = "fit_step"

    def matches(self, final: Any) -> bool:
        return callable(getattr(final, "fit_step", None))

    def declared_length(self, final: Any) -> int | None:
        limit = getattr(final, "get_step_limit", None)
        if not callable(limit):
            return None
        value = limit()
        return None if value is None else int(value)

    def patience(self, final: Any) -> int | None:
        get = getattr(final, "get_step_patience", None)
        if not callable(get):
            return None
        value = get()
        return None if value is None else int(value)

    def step(self, final: Any, Xt: Any, y: Any, *,
             first: bool, classes: np.ndarray | None) -> None:
        final.fit_step(Xt, y)

    def resolves_device(self, final: Any) -> bool:
        return callable(getattr(final, "device_params", None))

    def resolve_device(self, final: Any, gpu: bool) -> dict[str, Any]:
        if not self.resolves_device(final):
            return {}
        return dict(final.device_params(gpu=gpu) or {})

    def finalize_device(self, fitted: Any, configured: dict[str, Any]) -> None:
        move_torch_state_to_cpu(fitted)
        super().finalize_device(fitted, configured)


class _PartialFitAdapter(LoopStepAdapter):
    name = "partial_fit"
    step_method = "partial_fit"

    def matches(self, final: Any) -> bool:
        if _skorch_rejection(final) is not None:
            return False  # the skorch guard names the recipe (design D6)
        return callable(getattr(final, "partial_fit", None))

    def step(self, final: Any, Xt: Any, y: Any, *,
             first: bool, classes: np.ndarray | None) -> None:
        if first and classes is not None:
            final.partial_fit(Xt, y, classes=classes)
        else:
            final.partial_fit(Xt, y)


# --- the registry (design D1) ---------------------------------------------------------


_user_adapters: list[StepAdapter] = []

_BUILTIN_ORDER: tuple[StepAdapter, ...] = (
    _ProtocolAdapter(),
    _LightGBMAdapter(),
    _XGBoostAdapter(),
    _PartialFitAdapter(),
)


def register_step_adapter(adapter: StepAdapter) -> StepAdapter:
    """Register a user adapter for final estimators you cannot modify.

    The adapter takes part in matching for every session started after
    this call in this process — and, because the driver resolves the
    adapter once at ``fit`` and ships it with the trial payload, in that
    session's trials too. The most recent registration matches first,
    ahead of the step protocol, the built-in adapters and the
    ``partial_fit`` fallback. The adapter's class must live in an
    importable module (conformance check does a pickle round-trip).
    """
    _user_adapters.insert(0, adapter)
    return adapter


def resolve_step_adapter(final: Any) -> StepAdapter | None:
    """The single adapter matching ``final``, or None if it is not
    step-wise. Order: user adapters (newest first), the step protocol,
    LightGBM, XGBoost, the partial_fit fallback."""
    for adapter in [*_user_adapters, *_BUILTIN_ORDER]:
        if adapter.matches(final):
            return adapter
    return None


# --- the pipeline ---------------------------------------------------------------------


class StepwisePipeline(Pipeline):
    """A scikit-learn pipeline that can also train its final step by step."""

    def resolve_step_adapter(self) -> StepAdapter | None:
        """The adapter matched to the final estimator, or None."""
        return resolve_step_adapter(self.steps[-1][1])

    def supports_steps(self) -> bool:
        """True iff the final estimator trains step by step (design D4)."""
        return self.resolve_step_adapter() is not None

    def _require_steps(self) -> StepAdapter:
        final = self.steps[-1][1]
        adapter = resolve_step_adapter(final)
        if adapter is None:
            raise ValueError(not_stepwise_message(final))
        return adapter

    def _fit_preprocessing(self, X: Any, y: Any) -> Any:
        """Fit the preprocessing steps on (X, y); return the transformed X."""
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.fit_transform(Xt, y)
        return Xt

    def _fitted_pre(self) -> Pipeline | None:
        pre_steps = [(n, s) for n, s in self.steps[:-1]
                     if s is not None and s != "passthrough"]
        return Pipeline(pre_steps) if pre_steps else None

    def _install_fresh_final(self) -> Any:
        """Replace the final step with an unfitted clone and return it."""
        name, final = self.steps[-1]
        fresh = clone(final)
        self.steps = list(self.steps)
        self.steps[-1] = (name, fresh)
        return fresh

    def fit_steps(
        self,
        X: Any,
        y: Any,
        X_val: Any,
        y_val: Any,
        *,
        scorer: Callable[[Any, Any, Any], float],
        max_steps: int,
        on_step: Callable[[int, float, int], None],
        adapter: StepAdapter | None = None,
        on_model: Callable[[Any], None] | None = None,
    ) -> StepwiseResult:
        """Train the final estimator step by step on one split.

        After each step ``on_step(step, score, best_step)`` is called with
        the 1-based step number, that step's validation score and the best
        step so far. Training ends at the final estimator's own declared
        length, its own patience (measured on the scorer value), or
        ``max_steps``, whichever comes first.

        ``adapter`` is the driver-resolved adapter shipped with the trial
        payload; when None (driver-side calls), the adapter is resolved
        here through the registry. ``on_model`` receives the library's
        in-training model just before a step is reported, for adapters whose
        estimator exposes it only once training has ended.
        """
        adapter = adapter or self._require_steps()
        final = self.steps[-1][1]
        Xt = self._fit_preprocessing(X, y)
        tracker = StepTracker(
            max_steps=max_steps,
            on_step=on_step,
            patience=adapter.patience(final),
            declared_length=adapter.declared_length(final),
            on_model=on_model,
        )
        adapter.fit_steps(self, final, Xt, y, X_val, y_val,
                          scorer=scorer, tracker=tracker)
        return StepwiseResult(
            steps=tracker.steps,
            best_step=tracker.best_step,
            best_score=tracker.best_score,
        )

    def fit_with_length(self, X: Any, y: Any, n_steps: int,
                        adapter: StepAdapter | None = None) -> "StepwisePipeline":
        """Fit on (X, y) with the final estimator trained for ``n_steps``.

        Boosting finals get their length parameter set to ``n_steps`` with
        early stopping removed; loop-adapter finals get exactly
        ``n_steps`` step calls on a fresh clone (a step method or
        ``partial_fit`` would otherwise continue from any previously
        fitted state).
        """
        adapter = adapter or self._require_steps()
        Xt = self._fit_preprocessing(X, y)
        final = self._install_fresh_final()
        adapter.fit_with_length(final, Xt, y, int(n_steps))
        return self
