"""StepwisePipeline: a pipeline whose final estimator can train step by step.

Design D4: ``fit_steps`` runs on one training/validation split. It fits the
preprocessing steps once on the training rows, transforms both sides, then
trains the final estimator in steps, reporting a validation score (computed
with the session's real scorer) after each step:

- LightGBM's scikit-learn estimators: one step per boosting round, driven by
  a callback (the same mechanism the template used for ``lgb.train``). The
  estimator's parameters are left as configured — ``max_steps`` is the
  pruning scheduler's budget, never an estimator setting.
- Any estimator with ``partial_fit``: one step per pass over the training
  rows, capped at ``max_steps``.

``fit_with_length`` refits the final estimator for an exact number of steps
(the best step of a stepwise trial), used by the search's refit and by
promotion.

Patience comes from the final estimator's configured LightGBM early-stopping
setting and is applied to the scorer value; LightGBM's own metric-based
early stopping is not used during stepping, so validation and patience use
one metric.
"""

from __future__ import annotations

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

# LightGBM parameter names (and aliases) that configure early-stopping patience.
EARLY_STOPPING_KEYS = (
    "early_stopping_rounds",
    "early_stopping_round",
    "early_stopping",
    "n_iter_no_change",
)

# LightGBM parameter aliases for the boosting-round count. These take
# precedence over n_estimators, so fit_with_length must clear them for the
# requested length to control training.
ITER_COUNT_ALIASES = (
    "num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees",
    "num_round", "num_rounds", "nrounds", "num_boost_round", "max_iter",
)


@dataclass
class StepwiseResult:
    """Outcome of a stepwise training run."""

    steps: int  # steps actually trained
    best_step: int  # step with the best validation score
    best_score: float


def _lgbm_model_class():
    from lightgbm import LGBMModel

    return LGBMModel


class _StepViewBase(BaseEstimator):
    """A fitted-estimator view of a LightGBM booster at one boosting round.

    Wraps the fitted preprocessing chain, the in-training booster and a round
    number, so any scikit-learn scorer can score the model as of that round.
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
        if self.classes_ is not None and len(self.classes_) == 1:
            return np.repeat(self.classes_[0], len(X))
        if self.raw_output:
            # LGBMClassifier.predict also returns raw scores with a
            # callable objective.
            return self._raw(X)
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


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


class StepwisePipeline(Pipeline):
    """A scikit-learn pipeline that can also train its final step by step."""

    def supports_steps(self) -> bool:
        """True iff the final estimator trains step by step (design D4)."""
        final = self.steps[-1][1]
        return isinstance(final, _lgbm_model_class()) or hasattr(final, "partial_fit")

    def _require_steps(self) -> Any:
        final = self.steps[-1][1]
        if not self.supports_steps():
            raise ValueError(
                f"final estimator '{type(final).__name__}' cannot train step "
                "by step; supported finals are LightGBM's scikit-learn "
                "estimators and estimators with partial_fit"
            )
        return final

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
    ) -> StepwiseResult:
        """Train the final estimator step by step on one split.

        After each step ``on_step(step, score, best_step)`` is called with
        the 1-based step number, that step's validation score and the best
        step so far. Training ends at the final estimator's own length, its
        configured early stopping (measured on the scorer value), or
        ``max_steps``, whichever comes first.
        """
        final = self._require_steps()
        Xt = self._fit_preprocessing(X, y)
        if isinstance(final, _lgbm_model_class()):
            return self._fit_steps_lightgbm(
                final, Xt, y, X_val, y_val,
                scorer=scorer, max_steps=max_steps, on_step=on_step,
            )
        return self._fit_steps_partial(
            Xt, y, X_val, y_val,
            scorer=scorer, max_steps=max_steps, on_step=on_step,
        )

    def _fit_steps_lightgbm(
        self, final: Any, Xt: Any, y: Any, X_val: Any, y_val: Any,
        *, scorer: Callable, max_steps: int,
        on_step: Callable[[int, float, int], None],
    ) -> StepwiseResult:
        import lightgbm as lgb

        classifier = is_classifier(final)
        classes = np.unique(y) if classifier else None
        raw_output = callable(final.get_params().get("objective"))
        pre = self._fitted_pre()
        patience = _early_stopping_patience(final)
        state = {
            "steps": 0,
            "best_step": 0,
            "best_score": float("-inf"),
            "since_best": 0,
        }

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
            if iteration <= state["steps"]:
                return  # no new round since the last report
            # The view transforms the raw validation rows through the fitted
            # preprocessing chain, so any scorer works on them directly.
            score = float(scorer(view(env.model, iteration), X_val, y_val))
            if score > state["best_score"]:
                state["best_score"] = score
                state["best_step"] = iteration
                state["since_best"] = 0
            else:
                state["since_best"] += 1
            state["steps"] = iteration
            on_step(iteration, score, state["best_step"])
            if iteration >= max_steps or (
                patience is not None and state["since_best"] >= patience
            ):
                # EarlyStopException unwinds LightGBM's training loop
                # cleanly; the booster is left at its best iteration.
                raise lgb.callback.EarlyStopException(state["best_step"] - 1, [])

        # The estimator's own parameters are left as configured (a fixed or
        # searched n_estimators is honored); only the wrapper's automatic
        # early-stopping callback is disabled for the duration, because
        # patience here is measured on the scorer value instead.
        restore = _suppress_params(final, EARLY_STOPPING_KEYS)
        try:
            final.fit(Xt, y, callbacks=[callback])
        finally:
            restore()
        return StepwiseResult(
            steps=state["steps"],
            best_step=state["best_step"],
            best_score=state["best_score"],
        )

    def _fit_steps_partial(
        self, Xt: Any, y: Any, X_val: Any, y_val: Any,
        *, scorer: Callable, max_steps: int,
        on_step: Callable[[int, float, int], None],
    ) -> StepwiseResult:
        # partial_fit continues from whatever state the estimator holds, so
        # stepwise training starts from an unfitted clone of the final step.
        final = self._install_fresh_final()
        classes = np.unique(y) if is_classifier(final) else None
        best_step = 0
        best_score = float("-inf")
        steps = 0
        for step in range(1, max_steps + 1):
            if classes is not None and step == 1:
                final.partial_fit(Xt, y, classes=classes)
            else:
                final.partial_fit(Xt, y)
            score = float(scorer(self, X_val, y_val))
            if score > best_score:
                best_score = score
                best_step = step
            steps = step
            on_step(step, score, best_step)
        return StepwiseResult(steps=steps, best_step=best_step,
                              best_score=best_score)

    def _install_fresh_final(self) -> Any:
        """Replace the final step with an unfitted clone and return it."""
        name, final = self.steps[-1]
        fresh = clone(final)
        self.steps = list(self.steps)
        self.steps[-1] = (name, fresh)
        return fresh

    def fit_with_length(self, X: Any, y: Any, n_steps: int) -> "StepwisePipeline":
        """Fit on (X, y) with the final estimator trained for ``n_steps``.

        LightGBM finals get ``n_estimators=n_steps`` with early stopping
        removed; ``partial_fit`` finals get exactly ``n_steps`` passes on a
        fresh clone (``partial_fit`` would otherwise continue from any
        previously fitted state).
        """
        self._require_steps()
        Xt = self._fit_preprocessing(X, y)
        final = self._install_fresh_final()
        if isinstance(final, _lgbm_model_class()):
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
        else:
            classes = np.unique(y) if is_classifier(final) else None
            for step in range(1, int(n_steps) + 1):
                if classes is not None and step == 1:
                    final.partial_fit(Xt, y, classes=classes)
                else:
                    final.partial_fit(Xt, y)
        return self
