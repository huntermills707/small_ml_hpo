# Design

## Context

LightGBM is hard-wired in five places:
- `trainable.lightgbm_trial`: `lgb.train` with a per-round reporting callback, LightGBM early stopping, and `SystemExit` handling for ASHA stops.
- `tuning.build_scheduler`: ASHA with `max_t = num_boost_round`, or FIFO for greedy.
- `promotion.determine_training_length` / `refit`: the best iteration, and `lgb.train(num_boost_round=length)`.
- `promotion._run_unlocked`: `mlflow.lightgbm.save_model`.
- `config.UserConfig`: `fixed_params`, `num_boost_round` and `early_stopping_rounds` as top-level fields.

Outcome classification (`TrialRecord.outcome`) already relies on an explicit final `outcome` report, falling back to iteration counts. Seeds, trials tables and champion configs are JSON configs keyed by search-space names.

The planned changes add more LightGBM-specific code: `configure-trial-resources` injects `num_threads`, and `add-holdout-and-validation-strategies` adds a cross-validation path. This change lands between them, so cross-validation is written once against the adapter.

## Goals / Non-Goals

**Goals:**
- One small contract. Whether a model can be pruned is decided by the presence of `fit_steps` alone.
- LightGBM behavior and recorded results stay unchanged; it becomes the worked example.
- Scikit-learn pipelines, including step swapping, with JSON-safe configs.

**Non-Goals:**
- Classification (a separate change).
- Conditional search spaces beyond ignoring parameters of a swapped-out step.
- Adapters for other frameworks (XGBoost, torch). The documented contract makes them user code.
- Pruning scikit-learn estimators through `warm_start`/`partial_fit`. That is custom-adapter territory: the LightGBM adapter shows the pattern, and the README sketches a `warm_start` example.

## Decisions

**D1. The contract (`hpo_template.models.base`).** Duck-typed, documented as a `typing.Protocol` for readers:

```python
class Model(Protocol):
    identity: str                                    # recorded; changes force fresh
    def fit(self, params, X_train, y_train, X_val, y_val, *, seed, n_threads) -> Fitted
    def refit(self, params, X, y, *, seed, n_threads, length: int | None) -> Any
    def predict(self, model, X) -> np.ndarray
    def save_model(self, model, path: str) -> None   # an MLflow model directory
    # optional — presence turns pruning on:
    def fit_steps(self, params, X_train, y_train, X_val, y_val, *,
                  seed, n_threads, max_steps,
                  early_stopping: bool = True) -> Iterator[Step]
    max_steps: int                                   # required iff fit_steps exists
    early_stopping_rounds: int | None                # optional; patience on the step score
    # optional:
    def thread_params(self, n_threads, params) -> dict
```

- `Step(index, score)` is yielded once per step.
- The generator's `return` value is a `Fitted(model, score, best_step)`. `fit` returns the same `Fitted` with `best_step=None`.
- `refit(length=None)` means a single fit.
- `early_stopping=False` asks the adapter to run all `max_steps` without its own early stopping. The cross-validation driver (`add-holdout-and-validation-strategies`) uses it to apply early stopping to the fold mean, with the adapter's `early_stopping_rounds` as patience.
- Loading checks with `callable(getattr(model, name, None))` for `fit`/`refit`/`predict`/`save_model`, and checks `max_steps` when `fit_steps` exists. Errors name the missing member.
- Alternatives considered:
  - an explicit `prunable = True` flag: it can disagree with the methods present;
  - ABC inheritance: it forces imports on user code. Duck typing matches the user's preference.

**D2. Generic trial function** (`trainable.run_trial(config, model, data, metric, direction, seed, n_threads)`), replacing `lightgbm_trial`:
- **With `fit_steps`:** iterate, and call `tune.report({metric: score, "boosting_rounds": i+1, "best_iteration": best})` per step. The key names stay the same, so `TrialRecord` and trials tables are unchanged. When the generator returns, send the final report with `outcome="completed"`. `SystemExit` from ASHA is caught around the loop with today's handling.
- **Without it:** call `fit` once, then send one report with `outcome="completed"` and no training length.
- The final-round best-so-far reporting trick (today's callback) moves into the driver loop, so every step-wise adapter gets it.

**D3. Scheduler.** `build_scheduler` returns ASHA only when the mode is fresh or warm *and* the model has `fit_steps`, with `max_t = model.max_steps`. Otherwise it returns FIFO. `TrialRecord.outcome`'s fallback compares against `max_steps`, or treats the trial as completed when the model has no steps.

**D4. LightGBM adapter (`models.lightgbm.LightGBMModel`), the reference implementation.**
- Constructor: `fixed_params`, `num_boost_round` (= `max_steps`), `early_stopping_rounds`, `metric_name`, `direction`.
- `fit_steps` builds `lgb.Booster(params, train_set)` and calls `add_valid(val_set, "val")`. Each round it runs `booster.update()`, reads `booster.eval_valid()[0][2]`, tracks the best score and step, yields `Step`, and, when `early_stopping` is true, stops after `early_stopping_rounds` without improvement. Finally it returns `Fitted(booster, best, best_step)`. This makes the loop, and the early stopping inside it, explicit for readers writing their own adapters.
- `fit` = exhaust `fit_steps`.
- `refit` = `lgb.train(params, Dataset(X, y), num_boost_round=length)` with `ITER_COUNT_ALIASES` stripped, as today.
- `save_model` = `mlflow.lightgbm.save_model`.
- `thread_params` returns `{"num_threads": n}` unless `fixed_params` sets a thread alias.
- `identity = "lightgbm"`.
- Legacy configs: when the user module has no `model`, `UserConfig` builds `LightGBMModel` from the top-level fields.
- Equivalence: the step loop performs the same `update()` calls as `lgb.train` with early stopping. A test pins identical per-round metrics and the same best iteration against `lgb.train` for a fixed seed.

**D5. Scikit-learn adapter (`models.sklearn.SklearnModel(estimator, step_choices=None, identity=None)`).**
- **Per trial:** `est = sklearn.base.clone(estimator)`. Choice params (keys of `step_choices`) are resolved to `clone(step_choices[name][value])` (or the string `"passthrough"`). The step is set first, then the remaining params, after dropping any `step__*` key whose step is now `passthrough`/`None`. Then `est.set_params(**resolved)`, then `fit(X_train, y_train)`, then the score of `predict(X_val)` with `promotion.score_metric`.
- `refit` fits on `X`, `y` the same way.
- `save_model` = `mlflow.sklearn.save_model`.
- **Load-time check:** every search-space name must be either a `step_choices` key or a key of `clone(estimator).get_params(deep=True)`. Names under swappable steps are checked against every non-passthrough choice. The error names the parameter.
- **`thread_params`:** for each key in `get_params(deep=True)` that ends with `n_jobs` and is `None`, set it to `n`. Explicit values win.
- **`identity`:** derived from the supplied estimator when not given: `sklearn:` plus a canonical JSON of the step names and class qualnames, with swappable steps shown as `<choice:name>`. Fixed constructor arguments are not part of the identity, consistent with `fixed_params` today.
- The adapter has no `fit_steps`, so it is never pruned. A pipeline ending in `LGBMRegressor` is therefore not prunable either; this is documented.

**D6. Thread hook wiring.** `configure-trial-resources` injects `num_threads` directly. This change replaces that with `params = {**params, **model.thread_params(cpu, params)}` when the hook exists, in both trials and promotion fits.

**D7. Promotion.**
- The training length is the trial row's `best_iteration`/`training_length` when present. Otherwise, for a step-wise model, it comes from exhausting `fit_steps` on train/val. A single-fit model uses `None`.
- `refit` goes through the adapter, `test_score` through `model.predict`, and saving through `model.save_model`.
- Versions gain the tag `model_identity`. `get_champion` returns it, with a missing tag meaning `lightgbm`.
- `check_champion_runnable` fails first on an identity mismatch, with offending name `<model>`. The error says the model changed.

**D8. Compatibility and recording.**
- The parent run logs the param `model_identity`. `LoadedSession` reads it, defaulting to `lightgbm`.
- `session.run` compares each parent's identity with the current one before the space check. A mismatch is a force-fresh reason, with the existing warm-fallback and greedy-failure rules.
- The space fingerprint is unchanged: identity is a separate field, so existing LightGBM sessions keep their fingerprints.

**D9. Metric checks.** LightGBM keeps its eval-metric semantics. For any other model, `assert_scorable(metric.name)` runs at validation time, because validation scoring uses the same scorers as the test comparison.

## Risks / Trade-offs

- [The step loop could differ subtly from `lgb.train`, e.g. in early-stopping edge cases] → An equivalence test against `lgb.train`, plus the demo's data versions and decisions as a regression check.
- [The Booster API can't be stopped mid-`update()` by ASHA] → Same as today: ASHA stops at a `tune.report`, between steps.
- [Identity strings are too coarse (fixed constructor args are ignored) or too fine (a renamed step)] → Documented. Users can pass `identity=` explicitly to control when a change should force a fresh start.
- [Single-fit trials hide progress, and a slow estimator holds a slot until done] → Documented: budget and concurrency planning. Users who need pruning write `fit_steps`.
- [Pipelines with non-picklable steps fail when shipped to workers] → Documented: the estimator must be picklable (Ray requirement). The error surfaces as a failed trial with Ray's message.

## Migration Plan

No user action is needed: configs without `model` get `LightGBMModel` from the existing fields, and parent sessions and champion versions without an identity are read as `lightgbm`. `lightgbm_trial` is removed in favor of `run_trial`, and tests are updated. The README gains "Using your own model", covering:
- the contract;
- how pruning switches on and off;
- a scikit-learn pipeline with step swapping;
- a sketch of a `warm_start` step-wise adapter.
