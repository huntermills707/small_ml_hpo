# Tasks

## 1. Contract and LightGBM reference adapter

- [ ] 1.1 Create `src/hpo_template/models/base.py` with the documented `Model` protocol, `Step`/`Fitted` dataclasses, and `check_model(model)` (required members, `max_steps` iff `fit_steps`), raising errors that name the missing member; verify with unit tests for a complete model, one missing `save_model`, and one with `fit_steps` but no `max_steps`
- [ ] 1.2 Implement `models/lightgbm.py` `LightGBMModel` (Booster-API `fit_steps` with explicit early stopping that can be switched off with `early_stopping=False`, `fit`, `refit` stripping `ITER_COUNT_ALIASES`, `predict`, `save_model`, `thread_params`, `identity = "lightgbm"`) with docstrings written as the worked example; verify with a test showing per-step scores and the best iteration identical to `lgb.train` with early stopping for a fixed seed, and that `early_stopping=False` runs all `max_steps`
- [ ] 1.3 Map legacy top-level fields to `LightGBMModel` in `UserConfig.from_module` when `model` is absent, and run `check_model` on a supplied `model`; verify with `tests/test_config.py` cases for the legacy config and for a supplied incomplete model

## 2. Generic trials and scheduling

- [ ] 2.1 Replace `lightgbm_trial` with `trainable.run_trial` driving `fit_steps` (per-step reports with the existing keys, best-so-far on the final step, `SystemExit` handling) or a single `fit` (one final report); verify that the existing `tests/test_tuning.py` passes unchanged for LightGBM, plus a new test with a single-fit stub model
- [ ] 2.2 Make `build_scheduler` return ASHA only for fresh/warm with `fit_steps` (`max_t = model.max_steps`), else FIFO, and adapt the `TrialRecord.outcome` fallback; verify with tests that a single-fit model in a fresh session records no pruned trials and a step-wise stub can be pruned
- [ ] 2.3 Route the thread count through `model.thread_params` (replacing the direct `num_threads` injection from `configure-trial-resources`, if present); verify with tests for LightGBM `num_threads` and a pipeline's `n_jobs`, each with an explicit user value kept

## 3. Scikit-learn adapter

- [ ] 3.1 Implement `models/sklearn.py` `SklearnModel` (clone per trial, `step_choices` resolution, dropping params under passthrough steps, `set_params`, validation scoring with `score_metric`, `refit`, `predict`, `mlflow.sklearn` save, `n_jobs` hook, derived identity); verify with tests on a `Pipeline([("scaler", StandardScaler()), ("model", RandomForestRegressor())])`, including `scaler = none` ignoring `scaler__with_mean` and the config recording `"none"`
- [ ] 3.2 Add the load-time parameter-name check against `get_params(deep=True)` and step choices; verify that an unknown `model__no_such_param` fails config loading with the name in the error
- [ ] 3.3 Reject non-LightGBM sessions whose metric has no scorer before anything is recorded; verify with a session test that leaves no experiment

## 4. Promotion, compatibility and recording

- [ ] 4.1 Route training length, refit, test prediction and model saving in `promotion.py` through the adapter (no length search for single-fit models), and tag versions with `model_identity`; verify with promotion tests for LightGBM (unchanged lengths/decisions) and a pipeline (single refit, `mlflow.sklearn` model registered and loadable)
- [ ] 4.2 Read `model_identity` in `get_champion` (missing → `lightgbm`) and make an identity mismatch unrunnable, honoring `--allow-no-baseline`; verify with tests for both outcomes
- [ ] 4.3 Log `model_identity` on the parent run, read it in `load_parent_session` (missing → `lightgbm`), and force a fresh start on mismatch in `session.run`; verify with session tests: warm falls back with a "model change" reason, and greedy fails
- [ ] 4.4 Verify end to end: a fresh then warm session with a scikit-learn pipeline on the tiny frame, then the demo, unchanged (same data versions and promotion decisions)

## 5. Documentation

- [ ] 5.1 Add a README "Using your own model" section (contract table, "pruning is on when `fit_steps` exists", the LightGBM adapter as the worked example, pipeline + `step_choices` example, a `warm_start` adapter sketch, picklability and the identity notes) and a commented pipeline example in `user_config.py`; verify the README pipeline example loads via `load_user_config` and runs a 2-trial fresh session in a test
