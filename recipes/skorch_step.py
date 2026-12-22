"""A step-protocol recipe for skorch nets (design D10).

Copy this file into your project and adapt it — it is user code, not part
of the installed template. It subclasses ``NeuralNetRegressor`` so the net
trains one epoch per step under ``hpo_template`` pruning:

- ``fit_step`` runs exactly one epoch per call: ``initialize()`` on the
  first step starts from scratch, then ``partial_fit`` with ``max_epochs``
  temporarily set to 1. A *plain* skorch net reaching the generic
  ``partial_fit`` fallback would train ``max_epochs`` epochs per step;
  the template rejects it with an error pointing to this recipe.
- ``train_split=None``: the template scores every step with the session's
  own scorer on its own validation split, so the net's internal validation
  split — and its own early stopping — stay off while stepping.
- ``get_step_limit()`` returns ``max_epochs``: the declared training
  length, used exactly like ``n_estimators`` for the boosting libraries.
  A refit to the best step retrains for exactly that many epochs.
- ``get_step_patience()`` returns the ``step_patience`` constructor
  argument; patience is measured with the session's scorer.
- ``ReduceLROnPlateau`` is rejected: skorch rebuilds the scheduler on
  every ``partial_fit``, so its plateau history cannot survive one-epoch
  steps (a stepped fit would keep the initial rate where a plain fit
  reduces it). Epoch-counted schedulers such as ``StepLR`` are unaffected
  and are fine.

- ``device`` defaults to ``None`` (unset) instead of skorch's ``"cpu"``,
  so a session that reserves GPUs can place the net: ``device_params``
  returns the setting to apply to a clone. Unset, the net trains on CPU
  exactly as with ``device="cpu"``; an explicit device always wins.
  ``__setstate__`` keeps it unset: skorch turns ``None`` into ``"cpu"``
  when unpickling, and trials receive the net pickled. Inputs follow the
  module's actual device, so a net configured for ``"cuda"`` but refitted
  on a machine without a GPU still predicts, with ``device`` unchanged.
- the ``PrintLog`` sink is replaced with a module-level function that
  calls ``print`` at run time. skorch's default sink is a reference to the
  ``builtins.print`` object captured at import time, and Ray replaces
  ``builtins.print`` with its own progress hook at ``ray.init`` — so a net
  carrying the default sink no longer survives the plain pickle that
  ``promote`` saves the champion with. A recipe-local sink pickles by
  reference and always calls the current ``print``.

Verified in ``tests/test_nn_recipes.py``: the generic
``hpo_template.testing.check_stepwise`` conformance check and an
N-steps-versus-N-epochs equivalence test with a fixed seed.
"""

import warnings
from contextlib import contextmanager
from itertools import chain

from skorch import NeuralNetRegressor
from skorch.exceptions import DeviceWarning


def _stdout_sink(text):
    """PrintLog sink: resolves print at call time and pickles by
    reference (skorch's default sink breaks once Ray replaces
    builtins.print)."""

    print(text)


class StepNeuralNetRegressor(NeuralNetRegressor):
    """A skorch net satisfying the hpo_template step protocol."""

    def __init__(self, module, *args, step_patience=None, step_seed=None,
                 **kwargs):
        kwargs.setdefault("train_split", None)
        kwargs.setdefault("device", None)
        kwargs.setdefault("callbacks__print_log__sink", _stdout_sink)
        super().__init__(module, *args, **kwargs)
        self.step_patience = step_patience
        self.step_seed = step_seed

    def __setstate__(self, state):
        unset = state.get("device") is None
        with warnings.catch_warnings():
            if unset:  # skorch announces the "cpu" that is undone below
                warnings.simplefilter("ignore", DeviceWarning)
            super().__setstate__(state)
        if unset:
            self.device = None  # any weights were loaded onto the CPU

    @contextmanager
    def _device_of_module(self):
        """Point skorch at the device the module is on, not the configured
        one, while it moves inputs and targets."""
        tensor = next(chain(self.module_.parameters(),
                            self.module_.buffers()), None)
        if tensor is None:
            yield
            return
        configured = self.device
        self.device = tensor.device
        try:
            yield
        finally:
            self.device = configured

    def infer(self, x, **fit_params):
        with self._device_of_module():
            return super().infer(x, **fit_params)

    def get_loss(self, y_pred, y_true, *args, **kwargs):
        with self._device_of_module():
            return super().get_loss(y_pred, y_true, *args, **kwargs)

    def fit_step(self, X, y):
        # The first step starts from scratch; later steps continue the
        # initialized module and optimizer.
        if not getattr(self, "initialized_", False):
            if self.step_seed is not None:
                import torch

                torch.manual_seed(self.step_seed)
            self.initialize()
        self._check_step_schedulers()
        # partial_fit delegates to fit, which reads self.max_epochs; one
        # epoch per step means temporarily pinning it to 1 (restored after,
        # so get_params and the recorded config are untouched).
        saved_max_epochs = self.max_epochs
        self.max_epochs = 1
        try:
            self.partial_fit(X, y)
        finally:
            self.max_epochs = saved_max_epochs

    def _check_step_schedulers(self):
        """Reject schedulers whose state cannot survive one-epoch steps.

        skorch's LRScheduler rebuilds its scheduler on every partial_fit
        (on_train_begin). Epoch-counted policies (StepLR, ...) restore
        their position from net.history, but ReduceLROnPlateau's plateau
        history is rebuilt from scratch each step, so a stepped fit would
        follow a different schedule than a plain fit.
        """
        from skorch.callbacks import LRScheduler

        for _, callback in self.callbacks_:
            if not isinstance(callback, LRScheduler):
                continue
            policy = callback.policy
            name = getattr(policy, "__name__", None) or str(policy)
            if name == "ReduceLROnPlateau":
                raise ValueError(
                    "StepNeuralNetRegressor: ReduceLROnPlateau is not "
                    "supported for step-wise training — skorch rebuilds "
                    "the scheduler on every partial_fit, resetting its "
                    "plateau history, so stepped and plain fits would "
                    "follow different schedules. Use an epoch-counted "
                    "scheduler (e.g. StepLR) or step_patience pruning."
                )

    def get_step_limit(self):
        return self.max_epochs

    def get_step_patience(self):
        return self.step_patience

    def device_params(self, gpu):
        """The settings that place this net, given whether a GPU is
        available (the protocol's optional device method)."""
        if gpu:
            return {"device": "cuda"} if self.device is None else {}
        return {"device": "cpu"} if str(self.device).startswith("cuda") else {}
