# Proposal

## Why

Promotion is honest only if the test set is data that tuning never saw: hyperparameters chosen on old data, judged on new data. Today "new" can only mean "the most recent time window", and validation is a single time window too. In general, new data is not always temporal. It can be a new site, a new batch or a new region. And a single validation window is a noisy basis for model selection when there are few rows. Users need to declare what counts as new data, optionally reserve only part of it, and choose how the rest is validated.

## What Changes

- **Declared test holdout ("new data")**, configured per session in the user config and overridable on the CLI:
  - temporal: the most recent window of a time column (today's behavior);
  - group: rows whose value in a declared column is in a declared set, e.g. `site in {site_17}`;
  - custom: a user function that returns a true/false mask over the preprocessed snapshot;
  - optional **partial reservation**: only a fraction of the new rows is held out; the rest joins the training pool. The selection is deterministic from row contents, so the data version is stable.
- **Validation strategy** applied to everything not held out:
  - a **split** (one train/validation division): a temporal window (today's behavior), a single-split scikit-learn object (`ShuffleSplit(n_splits=1)`, `GroupShuffleSplit`), or a user function returning a validation mask;
  - **cross-validation** (two or more folds): any scikit-learn-style CV object (`KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, custom);
  - either one takes an optional groups column. A bare scikit-learn object is accepted as shorthand: one split means a split, more means cross-validation.
  - Under cross-validation, a step-wise model (e.g. LightGBM) reports the metric averaged across folds at every step, so ASHA pruning and early stopping keep working; a single-fit model (e.g. a scikit-learn pipeline) reports the fold mean once.
- **Columns**: the time column becomes optional (required only by temporal strategies). A temporal validation window is anchored at the temporal holdout's cut, exactly as today's split is. A group column used for holdout or validation is excluded from model features by default.
- **Data version** covers the holdout and validation configuration as well as the partition contents. The existing default configuration keeps producing identical versions.
- **Promotion** refits on all non-test rows. For step-wise models, the training length comes from the validation strategy (the best fold-mean step under cross-validation).
- Errors before any trial runs:
  - a declared group value absent from the snapshot;
  - an empty test set or training pool;
  - a cross-validation fold with an empty training or validation side;
  - a temporal strategy configured without a time column.
- **Backward compatible**: an existing `split = SplitConfig(val_window, test_window)` keeps working and maps to temporal holdout plus temporal-window validation. A config that declares a new-style holdout must also declare a validation strategy.
- Users own their splitter's randomness: a splitter that shuffles without a fixed seed is allowed, and its parameters are recorded.

## Capabilities

### New Capabilities
- `validation-strategies`: how the non-test pool is divided for model selection (a single split or cross-validation folds), how a trial's metric is aggregated across folds, and what is recorded about the strategy.

### Modified Capabilities
- `data-versioning`:
  - snapshot loading no longer always requires a time column;
  - the temporal split becomes one of several declared holdout strategies (group, custom, partial reservation);
  - the data version covers the holdout and validation configuration.
- `model-promotion`: the refit uses all non-test rows, with a training length determined by the configured validation strategy.

## Impact

- `src/hpo_template/data.py`:
  - holdout strategies, validation strategies and the prepared-data shape (pool + folds + test);
  - versioning, with the legacy hash path preserved.
- `src/hpo_template/trainable.py`: a cross-validation driver in the generic trial function from `add-model-adapters`. It runs step-wise models' folds in lockstep and reports the per-step mean; it fits single-fit models once per fold and reports the mean once.
- `src/hpo_template/promotion.py`: refit pool and training length from the strategy.
- `src/hpo_template/config.py`, `cli.py`: new fields (`holdout`, `validation`) and flags (`--holdout-values`, `--holdout-fraction`); `time_col` becomes optional.
- `src/hpo_template/tracking.py`: records the strategies and fold count.
- `user_config.py`, `demo/demo_config.py` (unchanged behavior), `README.md`, tests.
- Overlaps with `add-artifact-storage-uris` and `configure-trial-resources` in `config.py`, `cli.py` and `session.py`. No hard dependency; recommended order is storage → resources → models (`add-model-adapters`) → holdout → classification (`add-classification`).
- Memory: a cross-validation trial holds one LightGBM dataset per fold. Size the per-trial memory accordingly (see `configure-trial-resources`).
