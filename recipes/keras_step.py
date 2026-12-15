"""A step-protocol recipe for Keras models via scikeras (design D10).

Copy this file into your project and adapt it — it is user code, not part
of the installed template. Run Keras on the torch or JAX backend
(``KERAS_BACKEND=torch``); TensorFlow's thread pools ignore the trial's
thread environment (see the README's thread-contention pitfalls).

scikeras's ``partial_fit`` already trains exactly one epoch per call and
continues from the current epoch index (spike S2), so the recipe is thin:

- ``get_step_limit()`` returns ``epochs``: the declared training length,
  used exactly like ``n_estimators`` for the boosting libraries. A refit
  to the best step retrains for exactly that many epochs.
- ``get_step_patience()`` returns the ``step_patience`` constructor
  argument; patience is measured with the session's scorer.
- ``fit__shuffle=False``: Keras reseeds its per-epoch shuffle on every
  ``fit`` call, so with the default shuffling N single-epoch steps are not
  replay-equal to one N-epoch fit; with shuffling off and a fixed seed
  they are exactly equal (verified in ``tests/test_nn_recipes.py``). A
  trial is validated by the session's scorer on its own validation split,
  so per-epoch reshuffling buys nothing here.
- ``fit__validation_split=0``: no internal holdout while stepping; the
  template supplies the validation rows.

Verified in ``tests/test_nn_recipes.py``: the generic
``hpo_template.testing.check_stepwise`` conformance check and the
learning-rate schedule equivalence test (N single steps see the same
epoch-indexed schedule as one N-epoch fit).
"""

from scikeras.wrappers import KerasRegressor


class KerasStepRegressor(KerasRegressor):
    """A scikeras regressor satisfying the hpo_template step protocol."""

    def __init__(self, model, *args, step_patience=None, **kwargs):
        kwargs.setdefault("fit__shuffle", False)
        kwargs.setdefault("fit__validation_split", 0)
        super().__init__(model, *args, **kwargs)
        self.step_patience = step_patience

    def fit_step(self, X, y):
        # scikeras's partial_fit trains exactly one epoch per call and
        # continues from the current epoch index (spike S2).
        self.partial_fit(X, y)

    def get_step_limit(self):
        return self.epochs

    def get_step_patience(self):
        return self.step_patience
