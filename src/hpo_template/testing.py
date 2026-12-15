"""The public step conformance check (design D10).

``check_stepwise`` runs a step-wise estimator — or one with a registered
(or explicitly passed) adapter — on small data without the tuning engine:
no Ray, no MLflow. It verifies the observable adapter properties:

- steps are reported as 1, 2, 3, ... and training stops at the right step
  for the estimator's own patience and declared length;
- an exact-length refit performs the requested number of steps (counted
  for loop adapters) and equals training that many steps (predictions);
- step-wise training leaves the estimator's parameters unchanged;
- a classifier's step-wise predictions follow its ``classes_``;
- the adapter pickles (adapters must live in importable modules, so they
  can ship to trial workers).

The generic check never infers how many epochs a third-party library
performs inside one step call — the neural-net recipes carry that
library-specific equivalence test separately.
"""

from __future__ import annotations

import pickle
import re
from typing import Any, Callable

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import train_test_split

from hpo_template.stepwise import LoopStepAdapter, StepwisePipeline

REFIT_MESSAGE = (
    "exact-length refit does not equal training for the requested number "
    "of steps"
)


def _instrument(pipe: StepwisePipeline, method: str, counter: dict,
                key: str) -> Callable[[], None]:
    """Count calls of ``method`` on the pipe's final clone, returning a
    restore callable. Patches the class, so instances see the counter."""
    target = pipe.steps[-1][1]
    cls = type(target)
    had_own = method in cls.__dict__
    own = cls.__dict__.get(method)
    original = getattr(cls, method)  # resolved callable, for invocation

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        counter[key] += 1
        return original(self, *args, **kwargs)

    setattr(cls, method, counting)

    def restore() -> None:
        # Put back exactly what was on the class: an inherited method
        # (possibly through a descriptor such as available_if) must not
        # stay shadowed on the subclass.
        if had_own:
            setattr(cls, method, own)
        elif method in cls.__dict__:
            delattr(cls, method)

    return restore


_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")


def _norm_repr(value: Any) -> str:
    """repr with memory addresses normalized, so distinct clones of the
    same object (which have identity-based equality) compare equal."""

    return _ADDRESS.sub("0x?", repr(value))


def _values_equal(a: Any, b: Any) -> bool:
    """Structural comparison of parameter values. NumPy arrays compare
    element-wise (their repr abbreviates long arrays and can hide a
    change), containers recurse, and objects without meaningful equality
    fall back to address-normalized repr."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b),
                                       equal_nan=True))
        except Exception:
            return _norm_repr(a) == _norm_repr(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(
            _values_equal(x, y) for x, y in zip(a, b))
    if a is b:
        return True
    try:
        eq = a == b
    except Exception:
        eq = None
    if isinstance(eq, np.ndarray):
        return bool(eq.all())
    if eq is True or (isinstance(eq, np.bool_) and bool(eq)):
        return True
    # Identity-based __eq__ said nothing about value equality: decide by
    # repr (addresses normalized), as distinct clones must compare equal.
    return _norm_repr(a) == _norm_repr(b)


def check_stepwise(
    estimator: StepwisePipeline,
    X: Any,
    y: Any,
    *,
    scorer: Any = None,
    adapter: Any = None,
) -> None:
    """Verify the step-wise properties of ``estimator`` on (X, y).

    ``estimator`` must be a :class:`StepwisePipeline`; ``adapter``
    overrides registry matching (use it to check an adapter before
    registering it). Raises ``AssertionError`` naming the violated
    property; returns None when every property holds. The passed pipeline
    is fitted as a side effect, like any scikit-learn check.
    """
    if not isinstance(estimator, StepwisePipeline):
        raise TypeError(
            "check_stepwise expects a StepwisePipeline, got "
            f"'{type(estimator).__name__}'"
        )
    pipe = estimator
    final = pipe.steps[-1][1]
    if adapter is None:
        adapter = pipe.resolve_step_adapter()
    if adapter is None:
        raise AssertionError(
            f"'{type(final).__name__}' is not step-wise: no step adapter "
            "matches it"
        )
    scorer_ = check_scoring(pipe, scorer)
    y_array = np.asarray(y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y_array, test_size=0.4, random_state=0
    )

    params_before = clone(final).get_params()
    patience = adapter.patience(final)
    declared = adapter.declared_length(final)

    # --- step numbering, patience and the declared length -------------
    budget = 25
    best_at = 3
    seen: list[tuple[int, float, int]] = []
    calls = {"n": 0}

    def fake_scorer(est: Any, Xs: Any, ys: Any) -> float:
        calls["n"] += 1
        return -float(abs(calls["n"] - best_at))

    pipe.fit_steps(
        X_tr, y_tr, X_val, y_val,
        scorer=fake_scorer, max_steps=budget,
        on_step=lambda s, sc, b: seen.append((s, sc, b)),
        adapter=adapter,
    )
    steps = [s for s, _, _ in seen]
    assert steps, (
        "step numbering: the adapter reported no steps; the adapter must "
        "report steps through tracker.report"
    )
    assert steps == list(range(1, len(steps) + 1)), (
        f"step numbering: steps must be reported as 1, 2, 3, ..., got "
        f"{steps}"
    )
    stop = steps[-1]
    expected_candidates = [budget]
    if declared is not None:
        expected_candidates.append(declared)
    if patience is not None:
        expected_candidates.append(best_at + patience)
    expected_stop = min(expected_candidates)
    assert stop == expected_stop, (
        f"patience/declared length: training stopped at step {stop}, "
        f"expected {expected_stop} (budget {budget}, declared length "
        f"{declared}, patience {patience})"
    )
    expected_best = min(best_at, stop)
    assert seen[-1][2] == expected_best, (
        f"best step: expected {expected_best}, got {seen[-1][2]}"
    )

    # --- exact-length refit: call counts and equivalence --------------
    n_refit = 5
    if declared is not None:
        n_refit = min(n_refit, declared)
    step_method = getattr(adapter, "step_method", None)
    counters = {"refit": 0, "stepped": 0}

    refit_pipe = clone(pipe)
    restore = _instrument(refit_pipe, step_method, counters, "refit") \
        if step_method else (lambda: None)
    try:
        refit_pipe.fit_with_length(X_tr, y_tr, n_refit, adapter=adapter)
    finally:
        restore()

    stepped_pipe = clone(pipe)
    restore = _instrument(stepped_pipe, step_method, counters, "stepped") \
        if step_method else (lambda: None)

    rising_calls = {"n": 0}

    def rising_scorer(est: Any, Xs: Any, ys: Any) -> float:
        # Strictly increasing, so estimator patience can never stop this
        # run early: the stepped model must train exactly n_refit steps
        # to be comparable with the refit.
        rising_calls["n"] += 1
        return float(rising_calls["n"])

    try:
        stepped_pipe.fit_steps(
            X_tr, y_tr, X_val, y_val,
            scorer=rising_scorer, max_steps=n_refit,
            on_step=lambda *a: None,
            adapter=adapter,
        )
    finally:
        restore()

    if step_method is not None:
        assert counters["refit"] == n_refit, (
            f"{REFIT_MESSAGE}: fit_with_length made "
            f"{counters['refit']} {step_method} calls, expected {n_refit}"
        )
        assert counters["stepped"] == n_refit, (
            f"{REFIT_MESSAGE}: training for {n_refit} steps made "
            f"{counters['stepped']} {step_method} calls"
        )
    if is_classifier(final):
        np.testing.assert_array_equal(
            refit_pipe.predict(X_val), stepped_pipe.predict(X_val),
            err_msg=REFIT_MESSAGE,
        )
    else:
        np.testing.assert_allclose(
            refit_pipe.predict(X_val), stepped_pipe.predict(X_val),
            err_msg=REFIT_MESSAGE,
        )

    # --- classifier views ----------------------------------------------
    if is_classifier(final):
        captured: dict[str, Any] = {}

        def spy(est: Any, Xs: Any, ys: Any) -> float:
            if hasattr(est, "predict_proba"):
                captured["proba"] = est.predict_proba(Xs)
            captured["pred"] = est.predict(Xs)
            captured["classes"] = list(est.classes_)
            return float(scorer_(est, Xs, ys))

        view_pipe = clone(pipe)
        view_steps: list[int] = []
        view_pipe.fit_steps(
            X_tr, y_tr, X_val, y_val,
            scorer=spy, max_steps=n_refit,
            on_step=lambda s, sc, b: view_steps.append(s),
            adapter=adapter,
        )
        last_step = view_steps[-1]
        classes_expected = list(np.unique(y_tr))
        assert captured["classes"] == classes_expected, (
            "classifier view: classes_ must follow np.unique(y), got "
            f"{captured['classes']}, expected {classes_expected}"
        )
        if "proba" in captured:
            proba = np.asarray(captured["proba"])
            assert proba.shape == (len(X_val), len(classes_expected)), (
                f"classifier view: predict_proba must return one column "
                f"per class, got shape {proba.shape} for "
                f"{len(classes_expected)} classes"
            )
            np.testing.assert_allclose(
                proba.sum(axis=1), 1.0,
                err_msg="classifier view: probabilities must sum to 1",
            )
        refit_at_step = clone(pipe)
        refit_at_step.fit_with_length(X_tr, y_tr, last_step, adapter=adapter)
        if "proba" in captured:
            np.testing.assert_allclose(
                proba, refit_at_step.predict_proba(X_val),
                err_msg="classifier view: step probabilities must equal "
                        "an exact-length refit",
            )
        np.testing.assert_array_equal(
            captured["pred"], refit_at_step.predict(X_val),
            err_msg="classifier view: step predictions must equal an "
                    "exact-length refit",
        )

    # --- parameters unchanged ------------------------------------------
    params_after = pipe.steps[-1][1].get_params()
    if not _values_equal(params_before, params_after):
        raise AssertionError(
            "parameters changed: step-wise training must leave the "
            f"estimator's parameters unchanged; before {params_before!r}, "
            f"after {params_after!r}"
        )

    # --- adapter pickle round-trip ---------------------------------------
    module = type(adapter).__module__
    if module == "__main__":
        raise AssertionError(
            "adapter module: an adapter defined in '__main__' (a script "
            "or notebook) cannot ship to trial workers; move the adapter "
            "class into an importable module"
        )
    try:
        import importlib

        importlib.import_module(module)
    except Exception as exc:
        raise AssertionError(
            f"adapter module '{module}' does not resolve: {exc}; "
            "adapters must be defined in importable modules so they can "
            "ship to trial workers"
        ) from exc
    try:
        round_tripped = pickle.loads(pickle.dumps(adapter))
    except Exception as exc:
        raise AssertionError(
            f"adapter pickle round-trip failed: {exc}; adapters must be "
            "defined in importable modules so they can ship to trial workers"
        ) from exc
    if (getattr(round_tripped, "name", None) != adapter.name
            or not round_tripped.matches(final)):
        raise AssertionError(
            "adapter pickle round-trip: the unpickled adapter does not "
            "match the final estimator"
        )
