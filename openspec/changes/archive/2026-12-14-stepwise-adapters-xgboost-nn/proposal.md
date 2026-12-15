# Proposal

## Why

Pruning currently works only for LightGBM and for estimators with `partial_fit`. That support is hard-coded as `isinstance` branches in `StepwisePipeline` and in trial thread handling. XGBoost, Keras and PyTorch are the next expected final estimators, and more will follow. We need one stable extension point that does not depend on how each library interprets its own keyword arguments.

That dependence is already causing a silent bug. skorch's `partial_fit` trains `max_epochs` epochs per call, so a skorch net reaching the generic `partial_fit` path runs, for example, 100 epochs per "step." Thread contention is the other risk: some libraries default to all cores, and every concurrent trial would then fight for the whole node.

## What Changes

- **A public step-adapter extension point.** All step-wise support goes through a registry of adapters, matched in a fixed order:
  1. user-registered adapters;
  2. the step protocol on the estimator;
  3. the built-in LightGBM and XGBoost adapters;
  4. the generic `partial_fit` fallback.

  Built-in adapters use the same registration as user adapters. Each adapter can also set up the trial before training (threads now, device placement later).
- **A minimal step protocol** for bring-your-own estimators, including neural nets:
  - one required method that trains one more epoch, starting from scratch on its first call;
  - an optional declared training length (for example, `max_epochs`);
  - optional patience.

  An exact-length refit calls that method n times on a fresh clone, so the core never sets a library's length parameter.
- **One shared step tracker** owns the best step, patience and per-step reporting for every adapter. Validation and patience use the session's scorer regardless of library.
- **XGBoost support** through a built-in adapter:
  - one step per boosting round, using XGBoost's public callback API;
  - a step-wise view built on `booster.predict(iteration_range=...)`;
  - early stopping read from `early_stopping_rounds`;
  - labels handled exactly as XGBoost handles them.
- **Keras and PyTorch support through the step protocol**, not built-in adapters. We ship tested reference recipes: thin skorch and scikeras subclasses, run in CI against the locked dependency versions. Recipe-specific tests compare N steps with an ordinary N-epoch fit. A skorch net reaching the `partial_fit` fallback fails with an error pointing to the recipe, instead of silently running `max_epochs` epochs per step.
- **A public conformance check** verifies any adapter or protocol estimator on small data without Ray. It checks:
  - step numbering;
  - patience;
  - exact-length refit call counts and equivalence;
  - parameters unchanged after stepping;
  - step-wise views.

  The generic check verifies observable adapter behavior; it does not infer how many epochs a library performs inside a step. The neural-net recipes carry that library-specific equivalence test.
- **Thread safety: never default to all cores.**
  - Unset thread settings that a library publicly exposes are resolved to the trial's CPU count on the trial's clone (LightGBM, and now XGBoost `n_jobs`).
  - Each trial process sets the standard thread environment variables to its CPU count.
  - Each trial records its effective thread count where a library exposes it, with a warning when that exceeds the reservation.
  - Known pitfalls are documented, for example TensorFlow's thread pools and DataLoader workers.
- **The step budget is not the training length.** The declared training length governs, exactly as `n_estimators` does today. `fit` warns when a fixed declared length exceeds `max_iter`, because training then stops at `max_iter`.
- **The parent run records the chosen step adapter.**
- **Optional extras** `[xgboost]`, `[torch]` (torch + skorch, CPU wheels) and `[keras]` (keras + scikeras), with lazy imports.
- **GPU stays out of scope and remains rejected** in `resources_per_trial`. The per-trial setup hook is the planned place for device selection in a later proposal.

## Capabilities

### New Capabilities

- `step-adapters`:
  - the extension point by which any final estimator becomes step-wise: the adapter registry and matching precedence;
  - the step protocol for bring-your-own estimators;
  - the generic `partial_fit` fallback and the skorch guard;
  - the conformance check and the reference recipes for skorch and scikeras.

### Modified Capabilities

- `stepwise-training`:
  - Supported final estimators are now defined by the adapters, with XGBoost added.
  - XGBoost classifier step-wise views follow scikit-learn classifier semantics, like LightGBM's.
  - The step limit and early stopping are stated for any declared training length and patience, through one shared tracker, with a warning when a fixed length exceeds the step budget.
- `trial-resources`:
  - Resolving unset all-cores thread settings now covers every adapter, including XGBoost.
  - Trial processes limit thread environment variables to their reservation.
  - Child runs record the effective thread count, with a warning when it exceeds the reservation.
- `experiment-tracking`: the parent run records which step adapter the session used.

## Impact

- **Code:**
  - `src/hpo_template/stepwise.py`: adapters, the registry, the protocol and the tracker. The LightGBM logic moves into an adapter.
  - `src/hpo_template/search.py`: adapter resolution at `fit`, the step-budget warning and the recorded adapter name.
  - `src/hpo_template/tuning.py`: the resolved adapter and cloudpickled estimator payload passed to trials, with actor reuse explicitly disabled.
  - `src/hpo_template/trainable.py`: per-adapter trial setup and effective-thread snapshots included in trial reports, including reports made before pruning.
  - `src/hpo_template/tracking.py`: parent-run adapter metadata and child-run effective-thread metadata propagated from trial reports.
  - `src/hpo_template/promotion.py`: no expected change beyond using the same `fit_steps`/`fit_with_length`.
- **Public API:**
  - adapter registration and base classes;
  - the step protocol method names;
  - the conformance check.

  `StepwisePipeline` keeps its methods. `HoldoutSearch`'s `max_iter` keeps its meaning.
- **Dependencies:**
  - new optional extras for xgboost, torch + skorch and keras + scikeras;
  - torch from the CPU-only wheel index, set for its extra only.

  The core install is unchanged.
- **Tests and CI:**
  - conformance tests per adapter and per recipe, without Ray;
  - recipe-specific N-steps-versus-N-epochs equivalence tests;
  - neural-net session tests marked `slow`;
  - CI installs the extras from the committed lockfile.
- **Docs:**
  - the README sections on step adapters, the protocol and the recipes;
  - a thread-contention pitfalls section;
  - the advice to set `max_iter` ≥ the declared length.
- **Behaviour unchanged:** existing LightGBM and `partial_fit` sessions keep their current behaviour, except that a skorch net on the `partial_fit` path now fails with a clear error instead of training wrongly.
