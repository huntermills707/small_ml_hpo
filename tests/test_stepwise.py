"""Tests for stepwise.py (tasks 2.1-2.3, specs/stepwise-training)."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template.stepwise import (
    StepwisePipeline,
    _StepViewClassifier,
    _StepViewRegressor,
)


def make_reg_data(seed: int = 0, n: int = 240):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "x3": rng.normal(size=n),
    })
    y = pd.Series(2.0 * X["x1"] - X["x2"] + rng.normal(scale=0.1, size=n),
                  name="y")
    return train_test_split(X, y, test_size=0.25, random_state=3)


def make_clf_data(labels=("no", "yes"), seed: int = 0, n: int = 240):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n),
        "x3": rng.normal(size=n),
    })
    n_classes = len(labels)
    idx = (X["x1"] * 2 + X["x2"] + rng.normal(scale=0.3, size=n))
    cuts = np.quantile(idx, np.linspace(0, 1, n_classes + 1)[1:-1])
    y = pd.Series(np.array(labels, dtype=object)[np.digitize(idx, cuts)],
                  name="y")
    return train_test_split(X, y, test_size=0.25, random_state=3)


def reg_pipeline(n_estimators: int = 60, **kw) -> StepwisePipeline:
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(n_estimators=n_estimators, n_jobs=1,
                                min_child_samples=1, verbosity=-1, **kw)),
    ])


def clf_pipeline(n_estimators: int = 60, **kw) -> StepwisePipeline:
    return StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMClassifier(n_estimators=n_estimators, n_jobs=1,
                                 min_child_samples=1, verbosity=-1, **kw)),
    ])


def collect_steps():
    seen = []

    def on_step(step, score, best_step):
        seen.append((step, score, best_step))

    return seen, on_step


# --- 2.1 pipeline behavior and the partial_fit loop ---------------------------

def test_same_as_a_pipeline_when_fitted_normally():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    stepwise = reg_pipeline()
    plain = Pipeline(clone(stepwise).steps)
    stepwise.fit(X_tr, y_tr)
    plain.fit(X_tr, y_tr)
    np.testing.assert_allclose(stepwise.predict(X_val), plain.predict(X_val))


def test_sgd_final_reports_one_score_per_pass():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", SGDRegressor(random_state=0)),
    ])
    assert pipe.supports_steps()
    seen, on_step = collect_steps()
    scorer = get_scorer("neg_root_mean_squared_error")
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=scorer,
                            max_steps=5, on_step=on_step)
    assert [s for s, _, _ in seen] == [1, 2, 3, 4, 5]
    assert result.steps == 5
    assert result.best_step == max(seen, key=lambda t: t[1])[0]
    for _, score, _ in seen:
        assert np.isfinite(score)


class _SpyScaler(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.fit_rows_ = len(X)
        self.fit_total_ = float(np.asarray(X, dtype=float).sum())
        return self

    def transform(self, X):
        return X


def test_preprocessing_fitted_on_training_split_only():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = StepwisePipeline([
        ("spy", _SpyScaler()),
        ("model", LGBMRegressor(n_estimators=5, verbosity=-1)),
    ])
    seen, on_step = collect_steps()
    pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                   scorer=get_scorer("neg_root_mean_squared_error"),
                   max_steps=3, on_step=on_step)
    spy = pipe.named_steps["spy"]
    assert spy.fit_rows_ == len(X_tr)
    assert spy.fit_total_ == pytest.approx(float(np.asarray(X_tr).sum()))


def test_calibrated_classifier_is_not_stepwise():
    pipe = StepwisePipeline([
        ("clf", CalibratedClassifierCV(LGBMClassifier(n_estimators=5))),
    ])
    assert not pipe.supports_steps()
    X_tr, X_val, y_tr, y_val = make_clf_data()
    with pytest.raises(ValueError, match="CalibratedClassifierCV"):
        pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                       scorer=get_scorer("accuracy"), max_steps=3,
                       on_step=lambda *a: None)


# --- 2.2 LightGBM path and _StepView -------------------------------------------

def _full_fit_score(pipe: StepwisePipeline, step: int, X_tr, y_tr, X_val, y_val,
                    scorer):
    full = Pipeline(clone(pipe).steps)
    full.named_steps["model"].set_params(n_estimators=step)
    full.fit(X_tr, y_tr)
    return scorer(full, X_val, y_val)


def test_lgbm_regressor_step_scores_match_full_fits():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline()
    scorer = get_scorer("neg_root_mean_squared_error")
    seen, on_step = collect_steps()
    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=scorer, max_steps=20,
                   on_step=on_step)
    assert len(seen) == 20
    for step in (1, 5, 20):
        expected = _full_fit_score(pipe, step, X_tr, y_tr, X_val, y_val, scorer)
        assert seen[step - 1][1] == pytest.approx(expected)


@pytest.mark.parametrize("scorer_name", ["roc_auc", "neg_log_loss",
                                         "f1_macro", "accuracy"])
def test_lgbm_classifier_step_scores_match_full_fits(scorer_name):
    X_tr, X_val, y_tr, y_val = make_clf_data()
    pipe = clf_pipeline()
    scorer = get_scorer(scorer_name)
    seen, on_step = collect_steps()
    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=scorer, max_steps=15,
                   on_step=on_step)
    assert len(seen) == 15
    for step in (1, 7, 15):
        expected = _full_fit_score(pipe, step, X_tr, y_tr, X_val, y_val, scorer)
        assert seen[step - 1][1] == pytest.approx(expected)


def test_binary_string_labels_probability_shape_order_and_labels():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=("no", "yes"))
    pipe = clf_pipeline()
    captured = {}

    def spy_scorer(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["pred"] = est.predict(X)
        captured["classes"] = est.classes_
        return float(np.mean(est.predict(X) == y))

    seen, on_step = collect_steps()
    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=spy_scorer, max_steps=10,
                   on_step=on_step)
    proba = captured["proba"]
    assert proba.shape == (len(X_val), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert list(captured["classes"]) == ["no", "yes"]
    assert set(captured["pred"]) <= {"no", "yes"}

    # identical to a fully fitted scikit-learn classifier at that round
    full = Pipeline(clone(pipe).steps)
    full.named_steps["model"].set_params(n_estimators=10)
    full.fit(X_tr, y_tr)
    np.testing.assert_allclose(proba, full.predict_proba(X_val))
    np.testing.assert_array_equal(captured["pred"], full.predict(X_val))


def test_multiclass_probabilities_follow_classes_order():
    X_tr, X_val, y_tr, y_val = make_clf_data(labels=("low", "mid", "high"))
    pipe = clf_pipeline()
    captured = {}

    def spy_scorer(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["pred"] = est.predict(X)
        captured["classes"] = list(est.classes_)
        return float(np.mean(est.predict(X) == y))

    seen, on_step = collect_steps()
    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=spy_scorer, max_steps=10,
                   on_step=on_step)
    assert captured["proba"].shape == (len(X_val), 3)
    assert captured["classes"] == ["high", "low", "mid"]  # sorted, LGBM order
    full = Pipeline(clone(pipe).steps)
    full.named_steps["model"].set_params(n_estimators=10)
    full.fit(X_tr, y_tr)
    assert list(full.classes_) == captured["classes"]
    np.testing.assert_allclose(captured["proba"], full.predict_proba(X_val))
    np.testing.assert_array_equal(captured["pred"], full.predict(X_val))
    assert set(captured["pred"]) <= {"low", "mid", "high"}


def test_system_exit_from_on_step_unwinds_fit_steps():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline()

    def on_step(step, score, best_step):
        if step == 5:
            raise SystemExit(0)

    with pytest.raises(SystemExit):
        pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                       scorer=get_scorer("neg_root_mean_squared_error"),
                       max_steps=50, on_step=on_step)


def test_estimator_length_below_budget_completes():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline(n_estimators=50)
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                            scorer=get_scorer("neg_root_mean_squared_error"),
                            max_steps=100, on_step=on_step)
    assert result.steps == 50
    assert len(seen) == 50


def test_step_budget_caps_training_without_touching_params():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline(n_estimators=300)
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                            scorer=get_scorer("neg_root_mean_squared_error"),
                            max_steps=100, on_step=on_step)
    assert result.steps == 100
    assert len(seen) == 100
    assert pipe.named_steps["model"].get_params()["n_estimators"] == 300


# --- 2.3 patience and best-step tracking ---------------------------------------

def test_patience_stops_after_scorer_plateaus():
    """Improvement stops at round 35; patience 20 ends stepping at 55."""
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline(n_estimators=200, early_stopping_rounds=20)
    seen, on_step = collect_steps()
    calls = {"n": 0}

    def fake_scorer(est, X, y):
        calls["n"] += 1
        return -abs(calls["n"] - 35)  # best exactly at step 35

    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=fake_scorer,
                            max_steps=100, on_step=on_step)
    assert result.best_step == 35
    assert result.steps == 55
    assert seen[-1][0] == 55
    # the estimator's early-stopping setting is restored afterwards
    assert pipe.named_steps["model"].get_params()["early_stopping_rounds"] == 20


def test_fit_with_length_trains_exactly_that_many_trees():
    X_tr, _, y_tr, _ = make_reg_data()
    pipe = reg_pipeline(n_estimators=200, early_stopping_rounds=20)
    pipe.fit_with_length(X_tr, y_tr, 35)
    assert pipe.named_steps["model"].booster_.num_trees() == 35


def test_fit_with_length_partial_fit_final():
    X_tr, _, y_tr, _ = make_reg_data()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", SGDRegressor(random_state=0)),
    ])
    pipe.fit_with_length(X_tr, y_tr, 4)
    assert pipe.predict(X_tr[:3]).shape == (3,)


# --- review regressions -------------------------------------------------------

def test_zero_patience_means_disabled():
    X_tr, X_val, y_tr, y_val = make_reg_data()
    pipe = reg_pipeline(n_estimators=60, early_stopping_rounds=0)
    seen, on_step = collect_steps()
    result = pipe.fit_steps(X_tr, y_tr, X_val, y_val,
                            scorer=get_scorer("neg_root_mean_squared_error"),
                            max_steps=40, on_step=on_step)
    assert result.steps == 40  # zero patience must not stop at the first round


def test_fit_with_length_overrides_iteration_aliases():
    X_tr, _, y_tr, _ = make_reg_data()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(n_estimators=200, num_iterations=40,
                                verbosity=-1)),
    ])
    pipe.fit_with_length(X_tr, y_tr, 5)
    assert pipe.named_steps["model"].booster_.num_trees() == 5


def test_callable_objective_step_view_returns_raw_scores():
    """With a callable objective, LGBMClassifier's predict_proba and predict
    both return raw scores; the step view must match."""
    X_tr, X_val, y_tr, y_val = make_clf_data()

    def obj(y_true, y_pred):
        return y_pred - y_true, np.ones_like(y_pred)

    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMClassifier(n_estimators=30, n_jobs=1,
                                 min_child_samples=1, verbosity=-1,
                                 objective=obj)),
    ])
    captured = {}

    def spy(est, X, y):
        captured["proba"] = est.predict_proba(X)
        captured["pred"] = est.predict(X)
        return 0.0

    pipe.fit_steps(X_tr, y_tr, X_val, y_val, scorer=spy, max_steps=10,
                   on_step=lambda *a: None)
    assert captured["proba"].ndim == 1  # raw margins, not two columns
    full = Pipeline(clone(pipe).steps)
    full.named_steps["model"].set_params(n_estimators=10)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full.fit(X_tr, y_tr)
        np.testing.assert_allclose(captured["proba"], full.predict_proba(X_val))
        np.testing.assert_allclose(captured["pred"], full.predict(X_val))


def test_fit_with_length_partial_fit_starts_unfitted():
    X_a, _, y_a, _ = make_reg_data(seed=1)
    X_b, _, y_b, _ = make_reg_data(seed=2)
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", SGDRegressor(random_state=0)),
    ])
    pipe.fit_with_length(X_a, y_a, 4)
    pipe.fit_with_length(X_b, y_b, 1)
    fresh = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", SGDRegressor(random_state=0)),
    ])
    fresh.fit_with_length(X_b, y_b, 1)
    np.testing.assert_allclose(pipe.predict(X_b[:5]), fresh.predict(X_b[:5]))


def test_step_view_preserves_booster_thread_limit():
    calls = {}

    class Booster:
        params = {"num_threads": 1}

        def predict(self, X, **kwargs):
            calls.update(kwargs)
            return np.zeros(len(X))

    view = _StepViewRegressor(None, Booster(), 3)
    view.predict(np.ones((4, 2)))
    assert calls["num_threads"] == 1
    assert calls["num_iteration"] == 3


def test_single_class_lightgbm_training_split_predicts_observed_label():
    X_tr, X_val, _, _ = make_clf_data()
    y_tr = pd.Series(["no"] * len(X_tr))
    y_val = pd.Series(["no", "yes"] * (len(X_val) // 2))
    pipe = clf_pipeline(n_estimators=3)
    predictions = []

    def scorer(estimator, X, y):
        predictions.extend(estimator.predict(X))
        return float(np.mean(estimator.predict(X) == y))

    pipe.fit_steps(
        X_tr, y_tr, X_val, y_val,
        scorer=scorer, max_steps=3, on_step=lambda *args: None,
    )
    assert predictions
    assert set(predictions) == {"no"}


def test_single_class_callable_objective_preserves_raw_predictions():
    class Booster:
        params = {}

        def predict(self, X, **kwargs):
            return np.linspace(-1.0, 1.0, len(X))

    view = _StepViewClassifier(
        None, Booster(), 1, np.array(["no"]), raw_output=True
    )
    predictions = view.predict(np.ones((4, 2)))
    np.testing.assert_allclose(predictions, np.linspace(-1.0, 1.0, 4))


def test_replacing_final_step_does_not_mutate_shared_steps():
    X, _, y, _ = make_reg_data()
    steps = [("model", SGDRegressor(random_state=0))]
    first = StepwisePipeline(steps)
    second = StepwisePipeline(steps)
    original = steps[-1][1]

    first.fit_with_length(X, y, 1)
    assert steps[-1][1] is original
    assert second.steps[-1][1] is original
    assert first.steps[-1][1] is not original

    tuple_steps = StepwisePipeline((("model", SGDRegressor(random_state=0)),))
    tuple_steps.fit_with_length(X, y, 1)
    assert isinstance(tuple_steps.steps, list)
