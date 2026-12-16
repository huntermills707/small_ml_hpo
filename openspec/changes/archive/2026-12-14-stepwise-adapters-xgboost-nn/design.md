# Design

## Context

See proposal.md for why this change is needed. Current state:

- `StepwisePipeline` (`stepwise.py`) dispatches with `isinstance(final, LGBMModel)` or `hasattr(final, "partial_fit")` in `supports_steps`, `fit_steps` and `fit_with_length`.
- The LightGBM path drives training with a callback, scores a `_StepView*` of the in-training booster, and suppresses LightGBM's own early stopping. It applies patience to the scorer value.
- The `partial_fit` path has no patience and runs exactly `max_iter` passes.
- `trainable.py` resolves LightGBM's unset `n_jobs` to the trial's CPU count on the trial clone. Native pools are otherwise limited with `threadpool_limits`.
- `search.py` checks `supports_steps()` at `fit` and still rejects `gpu` in `resources_per_trial`.
- Promotion and refit call `fit_steps` and `fit_with_length` only through the pipeline, so they need no knowledge of the adapters.

Constraints:

- Parameter names follow the wrapped library. We don't rename `max_iter`, and clashes are documented.
- Library-specific behaviour stays isolated so that more libraries can be added.
- Threads must never default to all cores.
- Changes to library settings are minimal and only through public settings.

## Goals / Non-Goals

**Goals:**
- `StepwisePipeline` gets one dispatch point. Every library-specific detail lives behind an adapter.
- Existing LightGBM and `partial_fit` sessions behave exactly as they do today. The current test suite is the regression guard.
- Bring-your-own models need either nothing (`partial_fit`), a single method (the step protocol), or one registered adapter class.

**Non-Goals:**
- GPU. The `gpu` rejection stays. `prepare_trial` is the hook a later change extends with device placement.
- Built-in adapters for skorch or scikeras. They are covered by recipes only.
- Labels encoded on the user's behalf. Thread limits for TensorFlow beyond what its environment variables honour.
- Checking a searched training length against `max_iter`. Only fixed lengths are warned about.

## Decisions

### D1. Adapter registry, resolved on the driver, shipped with the trial

- **The adapter interface:** a `StepAdapter` base class with:
  - `name`;
  - `matches(final)`;
  - `declared_length(final)` and `patience(final)`;
  - `fit_steps(final, Xt, y, X_val, y_val, pre, tracker)`;
  - `fit_with_length(final, Xt, y, n)`;
  - `prepare_trial(final, resources)`.
- **The registry:** a module-level list in `stepwise.py`.
  - `register_step_adapter(adapter)` adds a user adapter at the front.
  - The built-ins are registered at import through the same function, in a fixed block below user adapters.
  - The `partial_fit` fallback always comes last.
  - Matching order is: user adapters (newest first), then the protocol, then LightGBM, then XGBoost, then the fallback.
- **When matching happens:** `HoldoutSearch.fit` resolves the adapter once on the driver. The adapter instance travels in the trial payload with the estimator, so trials never consult a worker-side registry. This is why a registration in the driver process applies to that session's trials.
- **Alternatives considered:**
  - Entry-point plugins: too heavy for a template.
  - Duck typing only: can't handle classes the user can't edit.

### D2. A shared StepTracker owns patience and the best step

Adapters call `tracker.report(step, score)`, which returns whether to stop. The tracker:

- holds `steps`, `best_step`, `best_score` and the steps since the last improvement;
- applies patience, which counts only strict improvements, as the LightGBM path does now;
- calls `on_step`;
- enforces the step budget and the declared length.

This replaces the duplicated bookkeeping in `_fit_steps_lightgbm` and `_fit_steps_partial`, so "one metric for validation and patience" holds for every adapter.

**Alternative considered:** letting each adapter track its own state. That repeats today's duplication and invites drift between adapters.

### D3. Two base shapes: callback adapters and loop adapters

- **`CallbackStepAdapter` (LightGBM, XGBoost).** The library runs the training loop. The adapter installs a callback, builds a view of the model at round i, and passes the view to the scorer.
- **`LoopStepAdapter` (protocol and `partial_fit`).** We run the loop on a fresh clone, call one step, score the pipeline itself, and report.
  - Exact-length refit means n step calls on a fresh clone.
  - Subclasses implement only `step(final, Xt, y, first)`.

Most user adapters will subclass `LoopStepAdapter`.

### D4. Step protocol names

| Member | Required? | Meaning |
|---|---|---|
| `fit_step(X, y)` | required | trains one more step; the first call starts from scratch |
| `get_step_limit()` | optional | returns the declared length, or `None` |
| `get_step_patience()` | optional | returns the patience, or `None` |

There is no library precedent to mirror. The `get_` prefix follows scikit-learn's accessor style and keeps these out of `get_params`. The names are deliberately distinct from `partial_fit`, so the protocol's meaning can't be confused with any library's incremental fitting.

### D5. XGBoost adapter uses public API only

- **Training.** The adapter temporarily sets `callbacks` (the existing ones plus ours) and `early_stopping_rounds=None` with `set_params`. Our callback is a `TrainingCallback` whose `after_iteration` scores the view and returns the tracker's stop flag. The original values are restored in `finally`, as `_suppress_params` does for LightGBM.
- **Patience** is the configured `early_stopping_rounds`.
- **Declared length** is `n_estimators`. XGBoost's scikit-learn API has no round-count aliases to clear.
- **The view.** `booster.inplace_predict(Xt, iteration_range=(0, i))`.
  - For classifiers: a binary output is stacked into two columns, and `predict` takes the argmax mapped through `classes_`.
  - `classes_` is computed from `y` exactly as `XGBClassifier.fit` computes it.
  - A test asserts that the view equals `XGBClassifier.predict*(iteration_range=(0, i))` on the fully fitted model.
- **Exact-length refit.** A fresh clone with `n_estimators=n` and `early_stopping_rounds=None`, then `fit`.
- **Trial setup.** An unset `n_jobs` is resolved to the trial's CPU count. This generalises `_resolve_trial_thread_settings` into a per-adapter `prepare_trial`.
- **Alternative considered:** attaching the booster to a shallow copy through the private `_Booster` attribute. Rejected because it relies on a private attribute.

### D6. Guard against plain skorch nets

The `partial_fit` fallback's `matches` rejects an instance of `skorch.NeuralNet`. It checks `sys.modules.get("skorch")` first, so skorch is never imported just to perform the check. The resulting error names the multi-epoch behaviour and the recipe. A protocol subclass is matched earlier, so the guard never blocks the recipe.

### D7. Thread setup before the estimator is loaded

- **Payload.** The trial payload carries the estimator and adapter as cloudpickled bytes. Before unpickling them, `run_trial` sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to the trial's CPU count. Torch therefore reads those values when it is imported. `tuning.run_tuning` still shares one payload through `tune.with_parameters`; only the per-trial unpickle point moves.
- **Fresh trial actors.** `TuneConfig` explicitly sets `reuse_actors=False`. A trial cannot inherit an already-imported torch or native thread pools from an earlier trial in a reused actor.
- **Thread limits and setup.** `threadpool_limits` stays as it is, and `prepare_trial` runs next.
- **Reporting before pruning can tear down the session.** Immediately before every `tune.report`, the trainable snapshots `threadpoolctl.threadpool_info()` and `torch.get_num_threads()` (only if torch is in `sys.modules`) and includes the snapshot in that report. Step reports therefore carry a snapshot after real training has loaded the native libraries; single-fit final and failure reports do the same. `TrialRecorder` retains the latest snapshot and `tracking.tag_child_runs` records it on the child run. Any value above the reservation adds a warning tag. A pruned trial uses its last landed step report, so correctness never depends on a post-training report after ASHA has torn down the AIR session.
- **Alternatives considered:**
  - Relying on Ray's own `OMP_NUM_THREADS` default: not documented as a guarantee.
  - Calling `torch.set_num_threads` ourselves: overrides user choices and is library-specific.
  - Recording only after training: loses thread metadata for pruned trials because ASHA can raise `SystemExit` inside `tune.report`.

### D8. Warning when the declared length exceeds the budget

At `fit`, the warning applies when pruning is enabled and two things hold:

- the adapter's `declared_length(final)` is not `None`;
- the exact pipeline parameter that controls it is not a key in `param_distributions`.

Each boosting adapter exposes the bare parameter name it reads on the final estimator. `HoldoutSearch` prefixes the `StepwisePipeline` final step name to form the full search-space key: for a final step named `model`, LightGBM's `n_estimators` becomes `model__n_estimators`. Membership is checked against that exact key, not against a bare name or an arbitrary suffix. A protocol adapter exposes no parameter name, so its declared length is always treated as fixed.

If the length is also greater than `max_iter`, the session warns through the same path as the shared-storage warning: `warnings.warn` plus a parent-run tag.

### D9. Extras and backends

- **New optional extras in `pyproject.toml`:**
  - `xgboost = ["xgboost>=3,<4"]`;
  - `torch = ["torch", "skorch"]`, with `[tool.uv.sources]` selecting an explicit CPU wheel index for torch, which only this extra includes;
  - `keras = ["keras>=3", "scikeras"]`.
- **Version policy.** The extras declare supported version ranges; they do not claim to pin exact versions for downstream installers. The committed `uv.lock` supplies the exact versions used by CI, and CI installs with `uv sync --locked` and the extras enabled.
- **Keras backend.** The CI and the Keras recipe use `KERAS_BACKEND=torch`. That avoids TensorFlow entirely and keeps the thread story to one runtime. TensorFlow stays usable but is listed as a pitfall.
- **The later GPU change** swaps the torch index for the GPU extra and does not touch the core.

### D10. Recipes and the conformance check

- **Recipe location.** Recipes live in `recipes/skorch_step.py` and `recipes/keras_step.py`: copyable user code, imported by the tests, not shipped in the wheel.
  - **skorch recipe:**
    - `fit_step` calls `initialize()` on the first step, then `partial_fit(X, y, epochs=1)`;
    - it is built with `train_split=None`;
    - its patience comes from a constructor argument;
    - `get_step_limit()` returns `max_epochs`.
  - **Keras recipe:**
    - `fit_step` calls `partial_fit` (one epoch);
    - `get_step_limit()` returns `epochs`;
    - `validation_split=0`;
    - the epoch counter is handled as spike S2 determines.
- **Conformance check.** `hpo_template.testing.check_stepwise(estimator, X, y, *, scorer=None, adapter=None)` runs the properties listed in the step-adapters spec. It needs no Ray or MLflow. Exact-length conformance compares stepwise predictions with an exact-length refit and, for loop adapters, counts the step calls in both paths. This detects an adapter whose refit performs the wrong number of steps; it cannot infer how many epochs a third-party library performs inside one call. The recipes separately compare N protocol steps with an ordinary N-epoch library fit. Built-in adapters and both recipes run the generic check in the fast test suite where the extra is installed, with `pytest.importorskip` otherwise.

### Spikes (each resolved as a task before the dependent work)

- **S1.** Confirm that the XGBoost view equals the fully fitted model's `iteration_range` predictions for binary and multiclass problems, and that callbacks set through `set_params` are honoured, on the XGBoost version locked for CI.
  - **Outcome (resolved, XGBoost 3.4.1):** confirmed on the locked version. `booster.inplace_predict(Xt, iteration_range=(0, i))` equals the fully fitted estimator's `predict`/`predict_proba(..., iteration_range=(0, i))` for regression (1D), binary (1D positive-class probability, stacked into two columns in `classes_` order) and multiclass ((n, k) matrix). `argmax` of the stacked binary probabilities equals `XGBClassifier.predict(..., iteration_range=(0, i))`. A `TrainingCallback.after_iteration` receives the live in-training `Booster` and returning True stops after the current round (4 rounds trained when stopped at epoch 3). `callbacks` set through `set_params` are honoured (one `after_iteration` call per boosting round). Two behaviours confirmed as XGBoost's own, passed through unchanged: string labels are rejected by `fit` with XGBoost's `ValueError` ("Invalid classes inferred from unique values of `y`"), and `early_stopping_rounds` without an `eval_set` raises "Must have at least 1 validation dataset for early stopping" — which is why the adapter suppresses the setting (restoring it afterwards) for the duration of `fit_steps`.
- **S2.** Find out whether scikeras `partial_fit` advances Keras's epoch index (the `initial_epoch` behaviour). The test: an epoch-based learning-rate schedule with N single steps should equal one `fit` of N epochs. If it doesn't advance, the recipe passes `initial_epoch` itself.
  - **Outcome (resolved, scikeras 0.13.0 / Keras 3.16.0):** it advances. scikeras's `partial_fit` fits exactly one epoch per call, passing `initial_epoch=self.current_epoch` (it also rejects `epochs`/`initial_epoch` overrides). Verified with an epoch-indexed `LearningRateScheduler`: six `partial_fit` calls see epochs 0-5, exactly like one six-epoch `fit`; `current_epoch` ends at 6. The recipe therefore does not pass `initial_epoch` itself. One caveat found and designed around: Keras reseeds its per-epoch shuffle on every `fit` call, so with the default `shuffle=True`, N single-epoch steps are not replay-equal to one N-epoch fit (prediction drift observed, max abs diff ~0.035 on the probe data). With `fit__shuffle=False` and a fixed seed the two are exactly equal (max abs diff 0.0, both for SGD and Adam). The recipe sets `fit__shuffle=False`.
- **S3.** Confirm that `torch.get_num_threads()` in a trial process equals the reserved CPUs when actor reuse is disabled and the environment is set before unpickling. Also verify that a pruned trial's last landed step report carries its effective-thread snapshot to the child run.
  - **Outcome (resolved, torch 2.15.0+cpu):** confirmed end-to-end by the slow session test (`tests/test_trial_threads.py::test_torch_threads_stay_within_the_reservation`). In-process probe first: with `OMP_NUM_THREADS=2` set before `import torch`, `torch.get_num_threads()` returns 2, and an explicit `torch.set_num_threads(8)` overrides it (the over-reservation warning path). In the real session — payload unpickled after the trial sets `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS` to the reservation, `TuneConfig(reuse_actors=False)` — every trial's `fit_step` saw `torch.get_num_threads() <= 2` and its child run records `hpo.threads` with no warning; a variant calling `set_num_threads(8)` records the count plus an `hpo.thread_warning` naming the library, the count and the reservation. One wrinkle found: torch's intra-op pool is an OpenMP pool, so an over-reservation shows up under both `torch` and `openmp` in the snapshot; the warning names the worst count, either library. Pruned step-wise trials carry their last landed step report's snapshot to the child run (`TrialRecord.latest_snapshot`), so no post-pruning report is needed.

## Risks / Trade-offs

- **The refactor could change LightGBM's behaviour.** Mitigation: move the logic as it is into the adapter and keep every existing stepwise, search and promotion test green with no test edits other than imports.
- **Moving the unpickle point (D7) could change how payloads are shared across trials, or increase memory use.** Mitigation: the bytes are still shared once through `tune.with_parameters`, and only the per-trial deserialisation moves, which happens per trial already.
- **A user adapter is defined in a `__main__` script and doesn't pickle to workers.** Mitigation: document that adapters must be importable, and have the conformance check try a pickle round-trip.
- **Recipes break as library APIs drift.** Mitigation: exact versions locked for CI, supported ranges declared by the extras, recipes exercised in CI, and fixes made in user-copied code, not in the core.
- **TensorFlow's thread pools ignore the environment.** Mitigation: the effective-thread warning makes it visible, and the docs recommend the torch or JAX backends.
- **Large torch and Keras environments make Ray's uv-hook venv build per `ray.init` expensive.** Mitigation: tests that use the extras call adapters directly without Ray where possible, the neural-net session tests are marked `slow`, and the README advises baking extras into the deploy image.
- **Pickled models trained on GPU won't load on a CPU host.** This is out of scope and is noted for the GPU proposal.

## Migration Plan

There are no breaking API changes. Existing sessions keep their recorded parameters, and the new parent-run tag (the step adapter) only appears on new sessions. Rollback means reverting the change. The new extras are optional, so installs without them are unaffected.
