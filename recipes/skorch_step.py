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

- ``get_step_patience()`` returns the ``step_patience`` constructor
  argument; patience is measured with the session's scorer.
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

from skorch import NeuralNetRegressor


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
        kwargs.setdefault("callbacks__print_log__sink", _stdout_sink)
        super().__init__(module, *args, **kwargs)
        self.step_patience = step_patience
        self.step_seed = step_seed

    def fit_step(self, X, y):
        # The first step starts from scratch; later steps continue the
        # initialized module and optimizer.
        if not getattr(self, "initialized_", False):
            if self.step_seed is not None:
                import torch

                torch.manual_seed(self.step_seed)
            self.initialize()
        # partial_fit delegates to fit, which reads self.max_epochs; one
        # epoch per step means temporarily pinning it to 1 (restored after,
        # so get_params and the recorded config are untouched).
        saved_max_epochs = self.max_epochs
        self.max_epochs = 1
        try:
            self.partial_fit(X, y)
        finally:
            self.max_epochs = saved_max_epochs

    def get_step_limit(self):
        return self.max_epochs

    def get_step_patience(self):
        return self.step_patience
