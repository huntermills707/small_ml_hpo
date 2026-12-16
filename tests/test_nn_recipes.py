"""Tests for the neural-net step recipes (tasks 6.1-6.4).

Skipped cleanly when the torch or keras extras are not installed. Keras
runs on the torch backend (set before any keras import), matching CI.
"""

import os
import pickle

import numpy as np
import pytest

os.environ.setdefault("KERAS_BACKEND", "torch")

pytest.importorskip("torch")

import torch.nn  # noqa: E402

from sklearn.preprocessing import StandardScaler  # noqa: E402

from hpo_template import promotion  # noqa: E402
from hpo_template.search import HoldoutSearch  # noqa: E402
from hpo_template.stepwise import StepwisePipeline  # noqa: E402
from hpo_template.testing import check_stepwise  # noqa: E402
from tests.conftest import make_tiny_frame  # noqa: E402


class TinyModule(torch.nn.Module):
    def __init__(self, n_features=2):
        super().__init__()
        self.lin = torch.nn.Linear(n_features, 1)

    def forward(self, x):
        return self.lin(x.float()).reshape(-1)


def make_skorch_net(**kw):
    import torch

    recipe = pytest.importorskip("recipes.skorch_step")
    torch.manual_seed(0)
    params = dict(module=TinyModule, max_epochs=6, lr=0.05, verbose=0,
                  train_split=None, step_seed=0)
    params.update(kw)
    return recipe.StepNeuralNetRegressor(**params)


def keras_model():
    import keras

    return keras.Sequential([
        keras.layers.Input(shape=(2,)),
        keras.layers.Dense(1),
    ])


def make_keras_net(**kw):
    pytest.importorskip("keras")
    pytest.importorskip("scikeras")
    from recipes.keras_step import KerasStepRegressor

    params = dict(model=keras_model, loss="mse", epochs=6, verbose=0,
                  random_state=42)
    params.update(kw)
    return KerasStepRegressor(**params)


def recipe_data(seed=0, n=120):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(scale=0.1, size=n)
    return X, y


# --- 6.1 the skorch recipe ----------------------------------------------------------


def test_skorch_recipe_matches_the_protocol_adapter():
    from hpo_template.stepwise import resolve_step_adapter

    adapter = resolve_step_adapter(make_skorch_net())
    assert adapter is not None and adapter.name == "step-protocol"


def test_skorch_recipe_one_epoch_per_step():
    X, y = recipe_data()
    net = make_skorch_net(max_epochs=10)
    for _ in range(4):
        net.fit_step(X, y)
    assert len(net.history) == 4  # exactly one epoch per step
    # a fresh net must not be initialized before its first step
    fresh = make_skorch_net(max_epochs=10)
    assert not getattr(fresh, "initialized_", False)


def test_skorch_recipe_epoch_equivalence():
    """N protocol steps with a fixed seed equal an ordinary fit of
    max_epochs=N (spec: recipe epoch equivalence)."""
    X, y = recipe_data()
    import torch

    torch.manual_seed(0)
    stepped = make_skorch_net(max_epochs=4)
    for _ in range(4):
        stepped.fit_step(X, y)
    torch.manual_seed(0)
    full = make_skorch_net(max_epochs=4)
    full.fit(X, y)
    np.testing.assert_allclose(stepped.predict(X), full.predict(X),
                               atol=1e-6)


def test_skorch_recipe_passes_check_stepwise():
    X, y = recipe_data()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", make_skorch_net(max_epochs=8, step_patience=3)),
    ])
    check_stepwise(pipe, X, y)


def test_skorch_recipe_rejects_reduce_lr_on_plateau():
    """skorch rebuilds the scheduler on every partial_fit, so a plateau
    scheduler's history cannot survive one-epoch steps; the recipe must
    reject it instead of silently following a different schedule than a
    plain fit."""
    pytest.importorskip("skorch")
    from skorch.callbacks import LRScheduler
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    X, y = recipe_data()
    net = make_skorch_net(max_epochs=4, callbacks=[
        ("lr", LRScheduler(ReduceLROnPlateau)),
    ])
    with pytest.raises(ValueError, match="ReduceLROnPlateau"):
        net.fit_step(X, y)
    # an epoch-counted scheduler is fine
    from torch.optim.lr_scheduler import StepLR

    net = make_skorch_net(max_epochs=4, callbacks=[
        ("lr", LRScheduler(StepLR, step_size=2)),
    ])
    net.fit_step(X, y)
    assert len(net.history) == 1


def test_skorch_recipe_checks_routed_scheduler_policy():
    pytest.importorskip("skorch")
    from skorch.callbacks import LRScheduler
    from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

    X, y = recipe_data()
    net = make_skorch_net(
        max_epochs=4,
        callbacks=[("lr", LRScheduler(ReduceLROnPlateau, step_size=2))],
        callbacks__lr__policy=StepLR,
    )
    net.fit_step(X, y)
    assert dict(net.callbacks_)["lr"].policy_ is StepLR

    net = make_skorch_net(
        max_epochs=4,
        callbacks=[("lr", LRScheduler(StepLR))],
        callbacks__lr__policy=ReduceLROnPlateau,
    )
    with pytest.raises(ValueError, match="ReduceLROnPlateau"):
        net.fit_step(X, y)


# --- 6.3 the Keras recipe ------------------------------------------------------------


def test_keras_recipe_matches_the_protocol_adapter():
    from hpo_template.stepwise import resolve_step_adapter

    adapter = resolve_step_adapter(make_keras_net())
    assert adapter is not None and adapter.name == "step-protocol"


def test_keras_recipe_learning_rate_schedule_equivalence():
    """The S2 test: an epoch-based LR schedule over N single steps equals
    one N-epoch fit (scikeras partial_fit advances the epoch index)."""
    pytest.importorskip("keras")
    pytest.importorskip("scikeras")
    import keras

    X, y = recipe_data()
    seen = []

    def schedule(epoch, lr):
        seen.append(epoch)
        return 0.1 / (epoch + 1)

    one = make_keras_net(epochs=6, callbacks=[
        keras.callbacks.LearningRateScheduler(schedule)])
    one.fit(X, y)
    assert seen == [0, 1, 2, 3, 4, 5]

    seen.clear()
    stepped = make_keras_net(epochs=6, callbacks=[
        keras.callbacks.LearningRateScheduler(schedule)])
    for _ in range(6):
        stepped.partial_fit(X, y)
    assert seen == [0, 1, 2, 3, 4, 5]


def test_keras_recipe_epoch_equivalence():
    """N protocol steps with a fixed seed equal an ordinary fit of
    epochs=N (shuffle disabled by the recipe — see design S2)."""
    X, y = recipe_data()
    stepped = make_keras_net(epochs=4)
    for _ in range(4):
        stepped.fit_step(X, y)
    full = make_keras_net(epochs=4)
    full.fit(X, y)
    np.testing.assert_allclose(stepped.predict(X), full.predict(X),
                               atol=1e-5)


def test_keras_recipe_passes_check_stepwise():
    X, y = recipe_data()
    pipe = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", make_keras_net(epochs=8, step_patience=3)),
    ])
    check_stepwise(pipe, X, y)


# --- 6.4 slow holdout sessions --------------------------------------------------------


def _session(tmp_path, name, net, kind, **kw):
    from optuna.distributions import FloatDistribution, IntDistribution

    df = make_tiny_frame(n_months=4, rows_per_month=25)
    X, y = df[["x1", "x2"]], df["y"]
    if kind == "skorch":
        space = {"model__lr": FloatDistribution(0.01, 0.2, log=True)}
    else:
        space = {"model__batch_size": IntDistribution(16, 64)}
    params = dict(
        estimator=StepwisePipeline([
            ("scale", StandardScaler()),
            ("model", net),
        ]),
        param_distributions=space,
        validation=0.25,
        scoring="neg_root_mean_squared_error",
        n_trials=3,
        max_iter=12,
        grace_period=2,
        reduction_factor=2,
        random_state=0,
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name=name,
        model_name=f"{name}_champion",
        max_concurrent_trials=2,
    )
    params.update(kw)
    return HoldoutSearch(**params), X, y


def _check_session(search, X, y):
    outcomes = list(search.cv_results_["outcome"])
    assert "completed" in outcomes
    assert search._best_training_length is not None
    # promotion works, and the champion survives a pickle round-trip
    outcome = search.promote(X, y)
    assert outcome.decision == promotion.DECISION_FIRST
    round_tripped = pickle.loads(pickle.dumps(search.best_estimator_))
    np.testing.assert_allclose(
        round_tripped.predict(X.head(8)), search.best_estimator_.predict(X.head(8))
    )


@pytest.mark.slow
def test_skorch_recipe_holdout_session_prunes_and_promotes(tmp_path):
    search, X, y = _session(
        tmp_path, "skorch",
        make_skorch_net(max_epochs=12, step_patience=4), kind="skorch",
    )
    search.fit(X, y)
    _check_session(search, X, y)
    net = search.best_estimator_.named_steps["model"]
    assert len(net.history) == search._best_training_length <= 12


@pytest.mark.slow
def test_keras_recipe_holdout_session_prunes_and_promotes(tmp_path):
    search, X, y = _session(
        tmp_path, "keras", make_keras_net(epochs=12, step_patience=4),
        kind="keras",
    )
    search.fit(X, y)
    _check_session(search, X, y)
    net = search.best_estimator_.named_steps["model"]
    assert net.current_epoch == search._best_training_length <= 12
