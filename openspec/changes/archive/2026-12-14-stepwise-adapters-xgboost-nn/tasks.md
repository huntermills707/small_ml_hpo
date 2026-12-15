# Tasks

## 1. Dependencies

- [x] 1.1 Add supported-range optional extras `xgboost`, `torch` (torch + skorch, torch from an explicit CPU-only uv index used only by this extra) and `keras` (keras + scikeras) to `pyproject.toml`; update `uv.lock` with the exact CI versions; and verify `uv sync --locked --extra xgboost --extra torch --extra keras` resolves on Python 3.13 and `uv sync --locked` without extras leaves the core install unchanged
- [x] 1.2 Update the CI workflow to install the extras from `uv.lock` with `uv sync --locked` for the test job and set `KERAS_BACKEND=torch`, and verify that the workflow file parses and the job installs the locked extras

## 2. Adapter core (behaviour unchanged for existing estimators)

- [x] 2.1 Add the `StepTracker` (best step, strict-improvement patience, step budget, declared length, `on_step`) with unit tests covering patience stop, budget stop, declared-length stop and all-NaN scores (best step 0)
- [x] 2.2 Add the `StepAdapter`, `CallbackStepAdapter` and `LoopStepAdapter` base classes and the registry with `register_step_adapter` and fixed precedence (D1), with unit tests showing that a user adapter beats a built-in one, the protocol beats `partial_fit`, and an unmatched estimator is reported as not step-wise
- [x] 2.3 Move the LightGBM path into a `CallbackStepAdapter` (views, early-stopping suppression, round-alias clearing, `n_jobs` resolution as `prepare_trial`), and verify that every existing test in `tests/test_stepwise.py`, `tests/test_search.py` and `tests/test_tuning.py` passes unmodified
- [x] 2.4 Move the `partial_fit` path into the fallback `LoopStepAdapter` (no patience, runs the budget) and add the skorch guard (D6), verified by the existing `partial_fit` tests and a new test that uses a stub class registered as `skorch.NeuralNet` in `sys.modules`
- [x] 2.5 Add the step-protocol `LoopStepAdapter` (`fit_step`, `get_step_limit`, `get_step_patience`; exact-length refit as n calls on a fresh clone) and verify it with a pure-NumPy toy protocol estimator: the scenarios for declared length, patience and refit to the best step
- [x] 2.6 Rewire `StepwisePipeline.supports_steps`, `fit_steps` and `fit_with_length` to the resolved adapter, resolve the adapter once in `HoldoutSearch.fit`, and extend `tuning.run_tuning` to ship it with the trial payload. Verify that the "not step-wise" error still names the final estimator and the ways out, and that promotion refits still pass `tests/test_promotion.py`
- [x] 2.7 Add the public conformance check `hpo_template.testing.check_stepwise` (step numbering, patience, exact-length refit call counts and prediction equivalence, parameters unchanged, classifier views, adapter pickle round-trip), and verify that it passes for LightGBM, the fallback and the toy protocol estimator. Verify that it fails with the right message for a toy adapter whose exact-length refit performs one extra step on an estimator whose predictions change every step; do not make the generic check infer library epochs per call
- [x] 2.8 Document step adapters, the step protocol, registration (adapters must be importable) and the conformance check in the README, and verify `tests/test_readme.py` passes

## 3. XGBoost adapter

- [x] 3.1 Spike S1: confirm that `inplace_predict(iteration_range=...)` views equal the fully fitted `XGBClassifier`/`XGBRegressor` predictions at round i (binary, multiclass, regression) and that `callbacks` set through `set_params` are honoured. Record the outcome in design.md
- [x] 3.2 Implement the XGBoost `CallbackStepAdapter` (callback, early-stopping suppression and restore, `n_estimators` as the declared length, exact-length refit, `n_jobs` resolution in `prepare_trial`), verified by tests for the XGBoost-rounds, XGBoost early-stopping and parameters-unchanged scenarios and by `check_stepwise`
- [x] 3.3 Implement the XGBoost classifier step views and verify the binary-probability scenario and the scenario where XGBoost rejects string labels
- [x] 3.4 Add a `slow` holdout-search session test with an XGBoost pipeline (pruning, refit to the best step, promotion), and verify it passes under `pytest -m "not k8s"`
- [x] 3.5 Add XGBoost to the README's supported estimators, with its label behaviour and `n_jobs` resolution, and verify `tests/test_readme.py` passes

## 4. Trial threads

- [x] 4.1 Extend `tuning.run_tuning` to ship the estimator and adapter to trials as cloudpickled bytes and explicitly set `TuneConfig(reuse_actors=False)`; unpickle them in `run_trial` after setting `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to the trial's CPU count. Verify that the environment holds those values when the estimator is unpickled and that actor reuse is disabled
- [x] 4.2 Spike S3, then test: a `slow` session with a torch-based protocol estimator and `resources_per_trial={"cpu": 2}` records torch's thread count as at most 2 in every trial
- [x] 4.3 Snapshot effective thread counts (`threadpool_info`, plus torch when it is loaded) immediately before every trial report, propagate the latest snapshot through `TrialRecorder` and `tracking.tag_child_runs` to each child run, and add a warning tag when any count exceeds the reservation. Verify counts within and above the reservation, and verify that a pruned step-wise trial records the snapshot from its last landed step report without a post-pruning report
- [x] 4.4 Extend the unset `n_jobs` resolution test to XGBoost (the trial uses 2 threads; the driver refit and the recorded config keep `n_jobs` unset)
- [x] 4.5 Add a README section on thread-contention pitfalls (never all cores, explicit settings win, TensorFlow ignores the environment so prefer the torch or JAX backend, DataLoader workers count against the reservation, refits on the driver are unlimited), and verify `tests/test_readme.py` passes

## 5. Session recording and the length warning

- [x] 5.1 Extend the parent-run metadata path in `tracking.py` to record the matched step adapter's name on step-wise sessions and nothing otherwise, and verify the XGBoost-session and session-without-step-wise-training scenarios
- [x] 5.2 Implement the warning for a declared length above the budget (D8: fixed lengths only), recorded on the parent run. Form the exact search-space key by prefixing the boosting adapter's bare length parameter with the pipeline's final step name; treat protocol lengths as fixed. Verify the fixed-epochs-above-the-budget scenario and that a searched `model__n_estimators` above `max_iter` gives no warning
- [x] 5.3 Document in the `HoldoutSearch` docstring and the README that `max_iter` is the pruning schedule's ceiling and should be at least the declared length, and verify `tests/test_readme.py` passes

## 6. Neural-net recipes

- [x] 6.1 Write the skorch recipe `recipes/skorch_step.py` (one epoch per step through `partial_fit(epochs=1)`, `train_split=None`, patience as a constructor argument, `max_epochs` as the declared length), and verify it with `check_stepwise` plus a test that N steps equal `max_epochs=N` with a fixed seed
- [x] 6.2 Spike S2: determine whether scikeras `partial_fit` advances the Keras epoch index, using a learning-rate schedule test (N steps vs. one N-epoch fit). Record the outcome in design.md
- [x] 6.3 Write the Keras recipe `recipes/keras_step.py` on the torch backend, applying S2's outcome, and verify it with `check_stepwise` and the learning-rate schedule test
- [x] 6.4 Add `slow` holdout-search session tests with each recipe (pruning, refit, promotion through a pickle round-trip), and verify they pass under `pytest -m "not k8s"`
- [x] 6.5 Document both recipes in the README (copy and adapt, why the wrapper's own split and early stopping are disabled, the skorch guard error), and verify `tests/test_readme.py` passes

## 7. Integration

- [x] 7.1 Install the locked dependencies with all extras and then with none, run `pytest -m "not k8s"` in both environments, and verify both pass (extra-dependent tests skip cleanly without the extras)
- [x] 7.2 Run `openspec validate stepwise-adapters-xgboost-nn --strict` and verify it passes

## Workflow follow-up

- Archive the change after review, then verify the specs `step-adapters`, `stepwise-training`, `trial-resources` and `experiment-tracking` read correctly.
