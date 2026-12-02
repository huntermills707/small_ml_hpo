# Design

## Context

- `data.prepare_snapshot` applies the hook, then `_split_by_time` (test = last window, val = the window before, train = the rest). It hashes all three splits plus the `SplitConfig` into the data version. `PreparedData` carries `train`/`val`/`test`, and `features` excludes only `target_col` and `time_col`.
- After `add-model-adapters`, `trainable.run_trial` drives a model adapter: step-wise adapters (`fit_steps`) report every step to Tune, and ASHA uses `training_iteration`; single-fit adapters report once and are never pruned. Today's code (before that change) trains one LightGBM booster on train against val.
- Promotion: `determine_training_length` reuses the trial's `best_iteration`, or else runs one early-stopped fit on val. `refit` then trains on train+val and scores on test.
- Seed selection ranks within sessions by percentile, so it does not care how a session validated.

## Goals / Non-Goals

**Goals:**
- Declared, explicit "new data" holdouts: temporal, group, custom, and partial.
- Validation as either a single split or cross-validation, using scikit-learn objects or a user function. Fold-mean per-step reporting keeps ASHA and early stopping.
- Data versions unchanged for the legacy configuration.

**Non-Goals:**
- Detecting new data automatically (for example, group keys unseen by the champion).
- A non-test holdout inside cross-validation folds (nested CV).
- Changing test scoring metrics, or adding classification metrics (`add-classification`).
- Model-specific CV shortcuts such as `lgb.cv`. All models go through the generic fold driver (D5).
- Running folds in parallel across nodes: a CV trial runs all its folds in one process, on one node (consistent with `configure-trial-resources`).

## Decisions

**D1. Strategy objects in `user_config.py`.** These are plain frozen dataclasses in `hpo_template.data` (holdouts) and `hpo_template.validation`:
- `holdout = TemporalHoldout(window=1, fraction=None)`
- `holdout = GroupHoldout(column="site", values=["site_17"], fraction=None, as_feature=False)`
- `holdout = CustomHoldout(fn=my_mask, name=None, fraction=None)`
- `validation = TemporalWindow(window=1)`
- `validation = Split(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0), groups="site", as_feature=False)`. `Split` also takes a user function `fn(pool) -> bool mask` marking the validation rows.
- `validation = CrossValidation(GroupKFold(5), groups="site", as_feature=False)`
- A bare scikit-learn object is shorthand: `get_n_splits() == 1` becomes `Split(obj)`, more becomes `CrossValidation(obj)`. A wrapper is only needed for `groups`/`as_feature`, or for a function.

`Split` and `CrossValidation` validate their fold counts. `Split` given an object that produces more than one split is rejected, and the error suggests `CrossValidation`. `CrossValidation` producing a single fold is rejected, and the error suggests `Split`. The fold count is read from `get_n_splits(X, y, groups)` once the pool exists, because some splitters only know it then. `TemporalWindow` is a built-in split.

Backward compatibility: when `holdout`/`validation` are absent and `split = SplitConfig(...)` is present, it maps to `TemporalHoldout(split.test_window)` + `TemporalWindow(split.val_window)`. Setting both `split` and either new field is an error, and so is a `holdout` without a `validation`. `time_col` becomes optional (default `None`). Temporal strategies validate that it is set.

CLI overrides cover only what changes per session: `--holdout-values V [V ...]` (valid only with `GroupHoldout`) and `--holdout-fraction F`. CLI values arrive as strings. They are cast to the holdout column's dtype once the snapshot is loaded (`pd.Series([...]).astype(col.dtype)`), and a value that fails to cast is an error naming it. Values from the user config are used as given.

Alternatives considered:
- string names like `--validation kfold:5`: too limiting for arbitrary splitters, and the user config is already Python;
- a single `CrossValidation` type that also accepts one-split objects: it works, but "cross-validation with one split" misnames the common single-split setup.

**D2. Pipeline shape.** The pipeline becomes snapshot → hook → holdout mask → (optional fraction sub-selection) → test vs pool → validation folds over pool. `PreparedData` gains:
- `pool` (all non-test rows, in canonical order);
- `folds: list[tuple[np.ndarray, np.ndarray]]` (positional indices into `pool`);
- `holdout_desc` and `validation_desc` (JSON-able dicts);
- `excluded_cols`.

`train`/`val` remain as properties when there is exactly one fold, so existing callers and tests keep working.

**D2a. Temporal anchoring.** A temporal validation window ends at an *anchor*:
- the temporal holdout's cut (`t_max - test_window` over the whole preprocessed snapshot) when the holdout is temporal;
- otherwise the pool's latest time.

So validation = pool rows with `anchor - window < t <= anchor`, and training = pool rows with `t <= anchor - window`. With the legacy mapping and no fraction, this reproduces `_split_by_time` exactly, time gaps included.

With a temporal holdout *and* a fraction, the unreserved recent rows lie after the anchor. They join the validation part, never training, so they still inform model selection but are never trained on during tuning. All non-test rows are used by the promotion refit.

**D3. Canonical order and deterministic partial holdout.** The pool and test are sorted exactly as `_sorted_for_hash` does today: by time if present, then by all other columns. Splitters therefore see a content-determined order, and time-ordered splitters see chronological order.

Partial holdout keeps a new row in test iff `hash_pandas_object(row) / 2**64 < fraction`, using a fixed salt. This is independent of seed and loader order. Exact duplicate rows go to the same side, which is acceptable and documented. The test set's size is approximate, not exact. An empty test set after sub-selection fails.

**D4. Versioning.** If the configuration is the legacy mapping (TemporalHoldout + TemporalWindow, no fraction, no exclusions), `compute_version` runs the existing code path unchanged, so versions stay identical. Otherwise it uses a `v2` hash:
- a header with `{"v": 2, "holdout": holdout_desc, "validation": validation_desc, "time_col", "excluded"}`;
- the test contents and the pool contents (hashed as today);
- the fold index arrays.

Descriptions:
- validation is described as its kind (`temporal_window`, `split` or `cross_validation`), plus the object's `type(obj).__qualname__` and `get_params()` (with a `repr` fallback), or a function's name for a function-based `Split`;
- a custom holdout uses `name or fn.__qualname__`.

Because the test and pool contents are hashed, a changed custom function body that changes the selection still changes the version.

**D5. CV through the model adapter, not `lgb.cv`.** This builds on `add-model-adapters`. With more than one fold, `run_trial` drives the folds itself:
- **Step-wise model** (has `fit_steps`): open one generator per fold with `early_stopping=False` and advance them in lockstep (`zip`). For each step, report the mean of the fold scores under the existing report keys; ASHA prunes on that value. Early stopping is applied to the mean with the adapter's `early_stopping_rounds` as patience, if it has one; otherwise the trial runs `max_steps`. Best step = the step with the best mean. The final report carries the best mean and `outcome="completed"`. ASHA's `SystemExit` is caught around the lockstep loop with the same handling as the single-fold loop.
- **Single-fit model:** call `fit` once per fold and send one final report with the mean of the fold scores.
- The single-fold path is the adapter path from `add-model-adapters`, unchanged.

Alternatives considered: `lgb.cv`. It is LightGBM-only, and reading its results needs care: keys use canonical metric names (`valid l1-mean` for `mae`), and ASHA's `SystemExit` passes straight through it. The generic driver works for every step-wise adapter and avoids both issues, because scores come from the adapter's own step reports.

**D6. Promotion.** The adapter's `refit` trains on `data.pool` (which equals train+val in the single-fold case). For step-wise models, the training length reuses a matching completed trial's best step. Otherwise it runs the same strategy as the trials: the single-fold step loop, or the lockstep fold driver (best mean step). Single-fit models have no training length.

**D7. Feature exclusion.** `excluded_cols` = time_col plus a group-holdout column and a CV groups column whose `as_feature` is False. `PreparedData.features` drops `target_col` and `excluded_cols`. The feature schema record marks excluded columns.

**D8. Failure checks** (in `prepare_snapshot`, before any trial):
- a temporal strategy without `time_col`;
- a holdout column missing;
- a declared group value absent;
- a custom mask with the wrong length or dtype;
- an empty test set or empty pool;
- the splitter or CV object raising, producing a fold with an empty side, or producing a fold count its wrapper does not allow;
- a function-based `Split` returning a mask of the wrong length or dtype.

The errors are the ones in the specs.

**D9. Recording.** Parent run params: `holdout` (JSON description), `holdout_test_rows`, `validation` (JSON description, including its kind) and `n_folds` (1 for any split). Trials-table rows need no new columns: the metric is the fold mean.

## Risks / Trade-offs

- [The legacy-hash path diverges from v2 over time] → Golden tests pin the legacy version of fixed frames, one with a time gap before the test window, to today's hex digests.
- [Splitters or CV objects with `shuffle=True` and no `random_state` make folds nondeterministic] → Accepted: the user owns their splitter's randomness. The splitter's parameters are recorded, and the README recommends a fixed `random_state`.
- [CV multiplies trial cost by k] → Documented. Users pick k and pair it with per-trial CPU and memory. ASHA still prunes on the mean.
- [GroupHoldout values change each session, so the version changes] → Intended: a different test set is different data. Scores stay comparable only within a version, as today.
- [Approximate size of a partial holdout] → Documented. The test row count is recorded.

## Migration Plan

No user action is needed: existing `user_config.py`, `demo/demo_config.py` and tests keep `split = SplitConfig(...)` and produce identical versions and behavior. The README adds an "Holdout and validation" section with group-holdout and GroupKFold examples.
