# Design

## Context

`HPOSearchCV` (`src/hpo_template/search.py`) is one `MetaEstimatorMixin, BaseEstimator` class with an explicit `__init__` of about 35 keyword parameters. Its `fit` runs in this order:

1. Validate parameters, including the ASHA settings, which are checked unconditionally today (`search.py:269-282`).
2. Resolve `cv` with `check_cv`.
3. Check pruning in `_validate_pruning`, which requires a step-wise estimator and `get_n_splits == 1` (`:360-381`).
4. Connect to Ray (`:402`).
5. Materialize the folds on the driver (`:408`).
6. Record the session and pass `enable_pruning`/`max_iter`/`grace_period`/`reduction_factor` into `tuning.run_tuning`, `tracking.ParentRunInfo`, `tag_child_runs` and `build_trials_rows`.

`self.enable_pruning` is also read after tuning:
- for the best-config refit (`:568`)
- for `_stepwise` and `_best_training_length` (`:613-616`)

Promotion reads `search.max_iter` and `folds[0]` directly in `_champion_training_length` (`promotion.py:316-341`).

Everything else after fold materialization is protocol-agnostic. The fast suite's `in_process_tuning` fixture (`tests/conftest.py:104`) fakes one completed trial with no `steps`/`best_step`. Its `make_search` helper uses `cv=3`.

scikit-learn's `get_params` discovers parameters from the concrete class's `__init__` signature. It raises on `*args` and silently ignores `**kwargs`. `__init__` must store each parameter unchanged under its own name. A base `**kwargs` `__init__` would therefore hide parameters from `get_params`/`clone` instead of failing.

## Goals / Non-Goals

**Goals:**
- Two public classes whose parameter sets make the invalid combination unrepresentable.
- One implementation of the session pipeline; the subclasses differ only in fold resolution and pruning settings.
- `get_params`/`set_params`/`clone` keep working on both classes.

**Non-Goals:**
- Passing an explicit validation dataset (`fit(X, y, X_val=..., y_val=...)`) is out of scope and planned as a follow-up change. `fit(X, y, groups)` remains the only data entry point, so data digests, retained folds and promotion refits are unchanged. `validation=PredefinedSplit(...)` covers the need meanwhile.
  - Why it's likely wanted: holdout-oriented tools (Keras `validation_data`, FLAML `X_val`/`y_val`, AutoGluon `tuning_data`, H2O `validation_frame`) accept explicit validation data. scikit-learn-style search estimators do not.
  - What the follow-up must decide: whether the best-config refit and promotion refits train on the training rows only or on training plus validation. Today they refit on everything passed to `fit`; a sugar version that concatenates and builds the split internally would quietly refit on the validation rows. It must also decide how the two datasets are digested and logged as MLflow dataset inputs.
- Storing a champion's training length on the registered model version is out of scope (see Risks).
- No change to modes, seed selection, the promotion decision, storage or cluster behaviour.
- No compatibility alias for `HPOSearchCV`.
- No migration of existing tracking stores. Old parent runs simply lack the new `protocol` param.

## Decisions

**D1. Private base plus two thin subclasses, each with a full explicit `__init__`.**
- `_BaseSearch` holds:
  - `fit`, `score`, `promote`, `summary` and the prediction delegation
  - the shared checks in `_validate_parameters`
  - three hooks:
    - `_validate_protocol()`: protocol-specific parameter checks
    - `_resolve_folds(X, y, groups) -> (folds, splitter_description)`: materializes the folds and checks the count and that no side is empty
    - `_pruning() -> PruningSettings | None`
- `fit` calls `_validate_protocol` and `_resolve_folds` with the other cheap checks, before `cluster.connect`. This preserves today's "fails before Ray or recording" guarantee and keeps these errors testable in the fast suite.
- `fit` resolves `_pruning()` once into a local `PruningSettings(enabled, max_iter, grace_period, reduction_factor)`. This one object drives tuning, tracking, the refit and the fitted state, and is stored as `self._pruning_settings`. Nothing after it reads `self.enable_pruning` or `self.max_iter`. This fixes the `:568`/`:613` reads for `CVSearch`, and promotion reads the stored settings instead of `search.max_iter`. As a side effect, `set_params(max_iter=...)` after `fit` can no longer change the champion probe budget.
- `HoldoutSearch` and `CVSearch` each declare the complete keyword signature.
- Shared defaults are module constants.
- Alternatives considered:
  - One class with mutually exclusive `validation=`/`cv=`. Rejected: it keeps invalid combinations expressible and keeps the misleading name.
  - A `**kwargs` base `__init__`. Rejected: hidden parameters.
- The implementation builds the two final classes directly. There is no interim `HPOSearchCV`-on-the-base step, which would need to re-create the cross-hook "pruning needs one split" check only to delete it.

**D2. Parameter names.**
- Names follow the implementations they mirror: `enable_pruning` and `max_iter` are `OptunaSearchCV`'s, which has the same concept, so both are kept. `enable_pruning` defaults to `True` on `HoldoutSearch`.
- `max_iter`, `grace_period` and `reduction_factor` exist only on `HoldoutSearch`.
- `CVSearch` keeps `cv=` with sklearn semantics (`None` means 5-fold).
- `HoldoutSearch` uses `validation=`. The name says what it holds, and it stops a `cv=5` habit from silently meaning k folds.
- Known costs, accepted:
  - `max_iter` clashes with estimator settings of the same name: LightGBM's alias for boosting rounds today; scikit-learn's `SGD*`, `MLP*` and `HistGradientBoosting*` (epochs or iterations); and whatever later step-wise adapters expose (XGBoost, Keras, PyTorch are expected to follow LightGBM). The search's `max_iter` is only the step budget, counted in whatever one step is for the final estimator (a boosting round, a `partial_fit` pass, an epoch). An estimator's own `model__max_iter` (or `n_estimators`, `epochs`, …) is a separate, honoured setting, and training ends at whichever comes first. The README and the `HoldoutSearch` docstring state this once, generically, rather than per library.
  - Dropping the `*SearchCV` suffix departs from scikit-learn, Optuna and skopt. That is deliberate: the suffix advertised the protocol that disables pruning.

**D3. Holdout resolution (`_resolve_folds`).**
- **Rejected inputs:** `numbers.Integral` (which covers `bool` and NumPy integers) and `None` are rejected first. `check_cv(np.int64(3))` would otherwise silently mean 3 folds, and `check_cv(None)` would mean 5.
- **Float in (0, 1):** gives one pair. The validation count is `ceil(round(f * n, 9))`, so `0.07 * 400` gives 28, not 29. Validation is the last rows in the given order.
  - It is not shuffled or stratified. This is Keras's `validation_split` convention, chosen for temporally ordered data.
  - A float with `groups is not None` is an error that points to `GroupShuffleSplit(n_splits=1)`.
- **Anything else:** goes through `check_cv` with the classifier flag and is materialized.
- **Checks for every form:** exactly one pair, and non-empty training and validation sides.
- **Recorded splitter:** a float is recorded as `holdout(fraction=<f>)`. It goes under the existing `cv` tracking key, kept so both protocols share one key.

**D4. Default pruning on; the step-wise check is unchanged in substance.**
- A `HoldoutSearch` around a non-step-wise pipeline fails at `fit` with an error naming `enable_pruning=False` and `CVSearch`.
- Optuna's `OptunaSearchCV` and Ray Tune's FIFO default are both off. The template deliberately departs from them because pruning is its main feature.
- Alternative considered: `"auto"`. Rejected because a silent fallback hides the main feature turning off.
- "Pruning needs one split" is this template's ASHA design, not a universal rule: Optuna can prune inside multi-fold CV. The proposal's Why is worded accordingly.

**D5. Internal layers accept an optional budget.**
- `run_tuning`, `build_scheduler`, `tag_child_runs`, `build_trials_rows` and `TrialRecorder.outcome` take `max_iter: int | None`.
- `CVSearch` passes `None`, which gives FIFO scheduling and single fits.
- `outcome()` returns before comparing steps in these cases:
  - a trial reported an explicit outcome (every caught single-fit path does)
  - Ray recorded an error (pre-fit `clone`/`set_params` failures land here)
- So `None` is never compared. `outcome()` asserts this rather than defaulting.
- Direct `run_tuning` tests in `tests/test_tuning.py` keep passing explicit budgets and are otherwise untouched.

**D6. Tracking.**
- `ParentRunInfo` gains `protocol: "holdout" | "cv"`.
- ASHA fields are `None` for `CVSearch` and are logged only when not `None`. `HoldoutSearch` always logs them, whether or not pruning is enabled, matching its unconditional validation. `enable_pruning` is always logged.
- `load_parent_session` reads only `scorer`/`direction`, the trials table, space and estimator identity. Cross-protocol parents therefore need no code change. The spec requires tests in both directions and for greedy.

**D7. `cv_results_` keeps its name on both classes.**
- It is scikit-learn's results-attribute convention, which pandas-based tooling expects.
- The holdout shape (one split column, std 0) and the best-step meaning of `best_score_` under pruning are specified in the search-estimator delta ("Holdout results") and documented in the README.
- With pruning on, holdout and CV `best_score_` values are not directly comparable. The README says so.

## Risks / Trade-offs

- [Two ~35-parameter signatures drift apart] → A parity test compares the names of the shared parameters and checks each default by identity (`is`, so `np.nan` compares correctly). It also asserts that every `__init__` parameter is stored unchanged (`getattr(est, k) is v` for sentinel values).
- [The trailing fraction is unstratified, and a row-count cut can land mid-period on time-bucketed data] → The README points classifiers to `StratifiedShuffleSplit(n_splits=1)` and bucketed data to `validation=PredefinedSplit(...)`, built from `temporal_split`, as the demo does. Groups with a fraction is an error rather than a silent leak.
- [Default `enable_pruning=True` makes a non-step-wise `HoldoutSearch` fail by default] → The error names both fixes.
- [Champion training length across protocols] → It comes only from the current session, which is existing behaviour. A `CVSearch` promoting over a champion registered by a pruned `HoldoutSearch` refits the champion with one full-length fit rather than its best-step length. Under the new defaults this path becomes common. It is documented in the README Promotion section; recording the length on the model version is a possible follow-up.
- [Breaking external notebooks or scripts] → Accepted. The package is pre-1.0 (0.1.0) with no API stability promise, and the `ImportError` is immediate. The README's "Migrating" section gets an `HPOSearchCV` mapping.
- [Fast-suite coverage of the step-wise path] → The `in_process_tuning` double emits no `steps`/`best_step`, so `fit` would call `int(None)` on a pruning `HoldoutSearch`. The fixture is extended to emit them when pruning is enabled. That gives `fit_with_length`, `_stepwise` and `_champion_training_length` fast coverage.

## Migration Plan

This is a single-step rename in the repo; there is no rollback beyond reverting the commit. Existing MLflow stores stay readable: older parent runs lack `protocol`, and nothing reads it for seeding or promotion.
