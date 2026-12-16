"""Tests for the step-adapter core (tasks 2.1-2.7, specs/step-adapters)."""

import pickle
import sys
import types

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template.stepwise import (
    CallbackStepAdapter,
    LoopStepAdapter,
    StepAdapter,
    StepTracker,
    StepwisePipeline,
    _BUILTIN_ORDER,
    _user_adapters,
    register_step_adapter,
    resolve_step_adapter,
)
from hpo_template.testing import REFIT_MESSAGE, check_stepwise

from tests.test_stepwise import (
    clf_pipeline,
    collect_steps,
    make_clf_data,
    make_reg_data,
    reg_pipeline,
)


@pytest.fixture
def clean_registry():
    """Restore the user-adapter registry around registry-mutating tests."""
    saved = list(_user_adapters)
    _user_adapters.clear()
    try:
        yield
    finally:
        _user_adapters[:] = saved


def make_Xy(seed=0, n=120):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=n)
    return X, y


class ToyStepRegressor(BaseEstimator, RegressorMixin):
    """Pure-NumPy step-protocol estimator: one gradient pass per step."""

    def __init__(self, lr=0.5, max_steps=None, patience=None):
        self.lr = lr
        self.max_steps = max_steps
        self.patience = patience

    def fit_step(self, X, y):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, dtype=float)]
        y = np.asarray(y, dtype=float)
        if not hasattr(self, "coef_"):
            self.coef_ = np.zeros(Xb.shape[1])
            self.step_count_ = 0
        grad = Xb.T @ (Xb @ self.coef_ - y) / len(y)
        self.coef_ = self.coef_ - self.lr * grad
        self.step_count_ += 1

    def get_step_limit(self):
        return self.max_steps

    def get_step_patience(self):
        return self.patience

    def fit(self, X, y):
        for _ in range(int(self.max_steps or 10)):
            self.fit_step(X, y)
        return self

    def predict(self, X):
        Xb = np.c_[np.ones(len(X)), np.asarray(X, dtype=float)]
        if not hasattr(self, "coef_"):
            raise RuntimeError("unfitted")
        return Xb @ self.coef_


def toy_pipeline(**kw):
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", ToyStepRegressor(**kw)),
    ])


# --- 2.1 StepTracker ------------------------------------------------------------


def test_tracker_patience_counts_only_strict_improvements():
    tracker = StepTracker(max_steps=100, on_step=lambda *a: None, patience=3)
    scores = [1.0, 2.0, 2.0, 2.0, 2.0]
    stops = [tracker.report(s, v) for s, v in enumerate(scores, start=1)]
    assert stops == [False, False, False, False, True]
    assert tracker.best_step == 2
    assert tracker.steps == 5


def test_tracker_budget_stop():
    tracker = StepTracker(max_steps=3, on_step=lambda *a: None)
    assert not tracker.report(1, 0.5)
    assert not tracker.report(2, 0.4)
    assert tracker.report(3, 0.6)
    assert tracker.best_step == 3
    assert tracker.best_score == pytest.approx(0.6)


def test_tracker_declared_length_stop():
    tracker = StepTracker(max_steps=100, on_step=lambda *a: None,
                          declared_length=2)
    assert not tracker.report(1, 0.5)
    assert tracker.report(2, 0.4)
    assert tracker.steps == 2


def test_tracker_all_nan_scores_keep_best_step_zero():
    tracker = StepTracker(max_steps=5, on_step=lambda *a: None, patience=2)
    for step in range(1, 6):
        tracker.report(step, float("nan"))
    assert tracker.best_step == 0
    assert tracker.best_score == float("-inf")


def test_tracker_calls_on_step_with_best_so_far():
    seen = []
    tracker = StepTracker(max_steps=10,
                          on_step=lambda s, sc, b: seen.append((s, sc, b)))
    tracker.report(1, 0.5)
    tracker.report(2, 0.4)
    tracker.report(3, 0.6)
    assert seen == [(1, 0.5, 1), (2, 0.4, 1), (3, 0.6, 3)]


# --- 2.2 the registry and matching precedence -----------------------------------


def test_builtin_matching_order_and_unmatched():
    from lightgbm import LGBMRegressor
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestRegressor

    assert resolve_step_adapter(LGBMRegressor()).name == "lightgbm"
    sgd = SGDRegressor()
    assert resolve_step_adapter(sgd).name == "partial_fit"
    unmatched = CalibratedClassifierCV(LGBMRegressor())
    assert resolve_step_adapter(unmatched) is None
    assert resolve_step_adapter(RandomForestRegressor()) is None
    pipe = StepwisePipeline([("model", RandomForestRegressor())])
    assert not pipe.supports_steps()
    with pytest.raises(ValueError, match="RandomForestRegressor") as exc:
        pipe.fit_steps(*make_reg_data()[:2], *make_reg_data()[2:],
                       scorer=get_scorer("r2"), max_steps=3,
                       on_step=lambda *a: None)
    message = str(exc.value)
    assert "register_step_adapter" in message
    assert "enable_pruning=False" in message


def test_user_adapter_beats_builtin_and_newest_wins(clean_registry):
    from lightgbm import LGBMRegressor

    class First(LoopStepAdapter):
        name = "first"

        def matches(self, final):
            return isinstance(final, LGBMRegressor)

        def step(self, final, Xt, y, *, first, classes):
            raise NotImplementedError

    class Second(First):
        name = "second"

    first, second = First(), Second()
    register_step_adapter(first)
    register_step_adapter(second)
    assert resolve_step_adapter(LGBMRegressor()) is second
    _user_adapters.remove(second)
    assert resolve_step_adapter(LGBMRegressor()) is first


def test_protocol_beats_partial_fit():
    class Both(BaseEstimator):
        def fit_step(self, X, y):
            return self

        def partial_fit(self, X, y, classes=None):
            return self

    adapter = resolve_step_adapter(Both())
    assert adapter is not None and adapter.name == "step-protocol"


def test_builtin_adapters_are_singletons_in_fixed_order():
    names = [a.name for a in _BUILTIN_ORDER]
    assert names == ["step-protocol", "lightgbm", "xgboost", "partial_fit"]


# --- 2.4 the partial_fit fallback and the skorch guard --------------------------


def test_skorch_guard_rejects_plain_neural_net_without_importing(
        clean_registry, monkeypatch):
    """A plain skorch net must be reported as not step-wise, with an error
    naming the multi-epoch partial_fit and the recipe (design D6). The
    guard reads sys.modules only: skorch is never imported by the check.
    monkeypatch.setitem restores a real skorch entry (the torch extra
    imports it in other test modules); a plain pop would clobber it."""
    stub = types.ModuleType("skorch")

    class NeuralNet(BaseEstimator):
        def partial_fit(self, X, y, classes=None):
            return self

    stub.NeuralNet = NeuralNet
    net = NeuralNet()
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "skorch", stub)
        assert resolve_step_adapter(net) is None
        message = None
        try:
            StepwisePipeline([("model", net)]).fit_steps(
                *make_reg_data()[:2], *make_reg_data()[2:],
                scorer=get_scorer("r2"), max_steps=3,
                on_step=lambda *a: None)
        except ValueError as exc:
            message = str(exc)
        assert message is not None
        assert "NeuralNet" in message
        assert "max_epochs epochs per call" in message
        assert "recipes/skorch_step.py" in message
    # once the stub is gone the guard is inert again
    assert resolve_step_adapter(net) is not None
    assert resolve_step_adapter(net).name == "partial_fit"


def test_fallback_runs_exactly_the_budget():
    X, y = make_Xy()
    pipe = StepwisePipeline([("model", SGDRegressor(random_state=0))])
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X[:80], y[:80], X[80:], y[80:],
                            scorer=get_scorer("r2"), max_steps=7,
                            on_step=on_step)
    assert [s for s, _, _ in seen] == list(range(1, 8))
    assert result.steps == 7


# --- 2.5 the step protocol --------------------------------------------------------


def test_protocol_declared_length_stops_training():
    X, y = make_Xy()
    pipe = toy_pipeline(max_steps=10)
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X[:80], y[:80], X[80:], y[80:],
                            scorer=get_scorer("r2"), max_steps=1000,
                            on_step=on_step)
    assert result.steps == 10
    assert [s for s, _, _ in seen] == list(range(1, 11))
    assert pipe.named_steps["model"].step_count_ == 10


def test_protocol_without_declared_length_runs_the_budget():
    X, y = make_Xy()
    pipe = toy_pipeline()
    result = pipe.fit_steps(X[:80], y[:80], X[80:], y[80:],
                            scorer=get_scorer("r2"), max_steps=30,
                            on_step=lambda *a: None)
    assert result.steps == 30


def test_protocol_patience_uses_the_session_scorer():
    """The scorer stops improving at step 12; patience 5 ends at 17."""
    X, y = make_Xy()
    pipe = toy_pipeline(patience=5)
    seen, on_step = collect_steps()
    calls = {"n": 0}

    def fake_scorer(est, Xs, ys):
        calls["n"] += 1
        return -abs(calls["n"] - 12)

    result = pipe.fit_steps(X[:80], y[:80], X[80:], y[80:],
                            scorer=fake_scorer, max_steps=1000,
                            on_step=on_step)
    assert result.best_step == 12
    assert result.steps == 17
    assert seen[-1][0] == 17


def test_protocol_refit_is_exactly_n_steps_on_a_fresh_clone():
    X_a, y_a = make_Xy(seed=1)
    X_b, y_b = make_Xy(seed=2)
    pipe = toy_pipeline(max_steps=50)
    pipe.fit_with_length(X_a, y_a, 7)
    assert pipe.named_steps["model"].step_count_ == 7
    # a second refit starts from scratch, not from the previous refit
    pipe.fit_with_length(X_b, y_b, 3)
    assert pipe.named_steps["model"].step_count_ == 3
    fresh = toy_pipeline(max_steps=50)
    fresh.fit_with_length(X_b, y_b, 3)
    np.testing.assert_allclose(pipe.predict(X_b[:5]), fresh.predict(X_b[:5]))


def test_protocol_refit_matches_stepped_training():
    X, y = make_Xy()
    stepped = toy_pipeline(max_steps=50)
    stepped.fit_steps(X[:80], y[:80], X[80:], y[80:],
                      scorer=get_scorer("r2"), max_steps=7,
                      on_step=lambda *a: None)
    refit = toy_pipeline(max_steps=50)
    refit.fit_with_length(X[:80], y[:80], 7)
    np.testing.assert_allclose(stepped.predict(X[80:]), refit.predict(X[80:]))


# --- 2.7 the conformance check ----------------------------------------------------


def test_lightgbm_declared_length_honors_iteration_alias_precedence():
    from lightgbm import LGBMRegressor

    adapter = resolve_step_adapter(LGBMRegressor())
    assert adapter.declared_length(LGBMRegressor(
        n_estimators=100, num_iterations=300,
    )) == 300
    assert adapter.declared_length(LGBMRegressor(
        n_estimators=100, num_iteration=300, n_iter=200,
    )) == 200
    assert adapter.declared_length(LGBMRegressor(n_estimators=100)) == 100


def test_check_stepwise_passes_for_lightgbm_regressor():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    check_stepwise(reg_pipeline(), X, y)


def test_check_stepwise_passes_for_lightgbm_classifier():
    X_tr, X_val, y_tr, y_val = make_clf_data()
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    check_stepwise(clf_pipeline(), X, y)


def test_check_stepwise_passes_for_lightgbm_with_early_stopping():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    X = np.vstack([X_tr, X_val])
    y = np.concatenate([y_tr, y_val])
    check_stepwise(reg_pipeline(n_estimators=200, early_stopping_rounds=20),
                   X, y)


def test_check_stepwise_passes_for_partial_fit_fallback():
    X, y = make_Xy()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", SGDRegressor(random_state=0)),
    ])
    check_stepwise(pipe, X, y)


def test_check_stepwise_passes_for_partial_fit_classifier():
    X, y = make_Xy()

    def to_classes(target):
        return (target > np.median(target)).astype(int)

    pipe = StepwisePipeline([
        ("model", SGDClassifier(loss="log_loss", random_state=0)),
    ])
    check_stepwise(pipe, X, to_classes(y))


def test_check_stepwise_passes_for_toy_protocol_estimator():
    X, y = make_Xy()
    check_stepwise(toy_pipeline(max_steps=40, patience=6), X, y)


def test_check_stepwise_detects_extra_refit_step():
    class ExtraStepAdapter(LoopStepAdapter):
        name = "extra-step"
        step_method = "fit_step"

        def matches(self, final):
            return isinstance(final, ToyStepRegressor)

        def step(self, final, Xt, y, *, first, classes):
            final.fit_step(Xt, y)

        def fit_with_length(self, final, Xt, y, n_steps):
            for _ in range(int(n_steps) + 1):  # one step too many
                self.step(final, Xt, y, first=False, classes=None)
            return final

    X, y = make_Xy()
    pipe = toy_pipeline(max_steps=40)
    with pytest.raises(AssertionError, match=REFIT_MESSAGE):
        check_stepwise(pipe, X, y, adapter=ExtraStepAdapter())


def test_check_stepwise_requires_an_importable_adapter():
    """A locally defined adapter class cannot pickle to trial workers; the
    check must fail naming the pickle round-trip."""

    class LocalAdapter(LoopStepAdapter):
        name = "local"
        step_method = "fit_step"

        def matches(self, final):
            return isinstance(final, ToyStepRegressor)

        def step(self, final, Xt, y, *, first, classes):
            final.fit_step(Xt, y)

    X, y = make_Xy()
    with pytest.raises(AssertionError, match="pickle round-trip"):
        check_stepwise(toy_pipeline(max_steps=40), X, y,
                       adapter=LocalAdapter())


def test_check_stepwise_rejects_a_non_pipeline():
    with pytest.raises(TypeError, match="StepwisePipeline"):
        check_stepwise(Pipeline([("model", SGDRegressor())]), *make_Xy())


def test_check_stepwise_flags_wrong_step_numbering():
    class SkippingAdapter(LoopStepAdapter):
        name = "skipping"
        step_method = "fit_step"

        def matches(self, final):
            return isinstance(final, ToyStepRegressor)

        def step(self, final, Xt, y, *, first, classes):
            final.fit_step(Xt, y)

        def fit_steps(self, pipe, final, Xt, y, X_val, y_val, *,
                      scorer, tracker):
            fresh = pipe._install_fresh_final()
            for _ in range(6):
                self.step(fresh, Xt, y, first=False, classes=None)
            # reports every step as step 2: numbering violation
            for _ in range(6):
                tracker.report(2, float(scorer(pipe, X_val, y_val)))

    X, y = make_Xy()
    with pytest.raises(AssertionError, match="step numbering"):
        check_stepwise(toy_pipeline(max_steps=40), X, y,
                       adapter=SkippingAdapter())


def test_check_stepwise_flags_an_adapter_that_reports_no_steps():
    class SilentAdapter(LoopStepAdapter):
        name = "silent"
        step_method = "fit_step"

        def matches(self, final):
            return isinstance(final, ToyStepRegressor)

        def step(self, final, Xt, y, *, first, classes):
            final.fit_step(Xt, y)

        def fit_steps(self, pipe, final, Xt, y, X_val, y_val, *,
                      scorer, tracker):
            fresh = pipe._install_fresh_final()
            self.step(fresh, Xt, y, first=True, classes=None)
            # never calls tracker.report

    X, y = make_Xy()
    with pytest.raises(AssertionError, match="reported no steps"):
        check_stepwise(toy_pipeline(max_steps=40), X, y,
                       adapter=SilentAdapter())


def test_check_stepwise_rejects_a_main_module_adapter(monkeypatch):
    X, y = make_Xy()
    pipe = StepwisePipeline([("model", SGDRegressor(random_state=0))])
    adapter = pipe.resolve_step_adapter()
    monkeypatch.setattr(type(adapter), "__module__", "__main__")
    with pytest.raises(AssertionError, match="__main__"):
        check_stepwise(pipe, X, y, adapter=adapter)


def test_check_stepwise_passes_for_a_classifier_without_predict_proba():
    X, y = make_Xy()
    y = (y > np.median(y)).astype(int)
    pipe = StepwisePipeline([
        ("model", SGDClassifier(loss="hinge", random_state=0)),
    ])
    check_stepwise(pipe, X, y)


def test_instrument_restore_leaves_no_shadow_on_inherited_methods():
    from types import SimpleNamespace

    from hpo_template.testing import _instrument

    class StepBase:
        def fit_step(self):
            return "base"

    class StepChild(StepBase):
        pass

    pipe = SimpleNamespace(steps=[("model", StepChild())])
    restore = _instrument(pipe, "fit_step", {"n": 0}, "n")
    restore()
    assert "fit_step" not in StepChild.__dict__
    assert StepChild().fit_step() == "base"


def test_params_comparison_is_structural_for_large_arrays():
    """NumPy abbreviates long-array reprs; the parameters-unchanged check
    must compare element-wise or a mid-array change goes undetected."""
    from hpo_template.testing import _values_equal

    a = np.zeros(2000)
    changed = a.copy()
    changed[1000] = 1.0
    assert not _values_equal(a, changed)
    assert _values_equal(a, a.copy())
    assert _values_equal({"w": [a]}, {"w": [a.copy()]})
    nan_a = np.array([1.0, np.nan])
    assert _values_equal(nan_a, np.array([1.0, np.nan]))


# --- built-in adapter pickleability (design D1 risk) ------------------------------


def test_builtin_adapters_pickle_round_trip():
    from lightgbm import LGBMRegressor

    for adapter in _BUILTIN_ORDER:
        round_tripped = pickle.loads(pickle.dumps(adapter))
        assert round_tripped.name == adapter.name
        assert type(round_tripped) is type(adapter)
    lgbm = _BUILTIN_ORDER[1]
    assert pickle.loads(pickle.dumps(lgbm)).matches(LGBMRegressor())
