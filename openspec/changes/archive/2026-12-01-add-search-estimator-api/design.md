# Design

## Context

Today a session is driven by `cli.py` → `session.run(settings, user_cfg)` (D11 ordering):
1. validate;
2. open the parent run;
3. check champion runnability;
4. `prepare_snapshot` (loader → hook → temporal split → version);
5. seeds from parents' `trials.jsonl`;
6. `tuning.run_tuning` (Ray Tune + `OptunaSearch` with `_StartupTPESampler`, ASHA or FIFO, `TrialRecorder`, `MLflowLoggerCallback` child runs);
7. trials table;
8. `promotion.run` (refit on train+val, test comparison, registry and alias);
9. finish the parent run.

LightGBM is called directly in `trainable.py` and `promotion.py`. The search space is our own `Param`/`Space` (fingerprint, compatibility, `to_tune`). Seed selection (`seeds.py`) is independent of all of this and stays.

Facts checked in this environment:
- Optuna 5.1 serializes distributions with `optuna.distributions.distribution_to_json`.
- `optuna_integration` is not installed. We mirror `OptunaSearchCV`'s public signature without depending on it.
- scikit-learn 1.9.1 and LightGBM 4.x (with `LGBMRegressor`/`LGBMClassifier` taking `callbacks` and `eval_set` in `fit`) are available.

## Goals / Non-Goals

**Goals:**
- A user-facing flow that reads like scikit-learn: construct → `fit` → `score`/`promote` → inspect.
- Keep the existing behavioral specs (modes, seeding, compatibility, tracking, promotion), retargeted to estimators, scorers and CV objects.
- Pruning via `StepwisePipeline` for LightGBM and `partial_fit` final estimators. Other estimators are unpruned and fully supported.

**Non-Goals:**
- A CLI (to be layered back later), and storage-URI or cluster preflights (the set-aside `add-artifact-storage-uris` / `configure-trial-resources` revisions).
- `OptunaSearchCV` parameters with no Ray equivalent or no current need: `n_jobs` (replaced by `max_concurrent_trials`), `study`, `subsample`, `timeout`, `callbacks`, `catch`. Also multi-metric `scoring` dicts and `refit=<str>`.
- Searching over whole pipeline steps as categorical *objects*: Optuna categoricals must be JSON-serializable primitives. Conditional (nested) spaces are also out of scope.
- Parallel fold fitting inside a trial: folds run in one trial process, on one node.
- Pruning under multi-fold cross-validation (a later change; D4).
- Template-managed label encoding: estimators handle labels.

## Decisions

**D1. Public surface** (`hpo_template/__init__.py` exports `HPOSearchCV`, `StepwisePipeline`, `temporal_split`):

```python
HPOSearchCV(
    estimator, param_distributions, *,
    # mirrored from OptunaSearchCV
    cv=None, scoring=None, n_trials=10, enable_pruning=False, max_iter=1000,
    refit=True, random_state=None, error_score=np.nan, return_train_score=False, verbose=0,
    # template
    mode="fresh", parents=(),            # parent run IDs (str) only
    n_seeds=1, n_startup_trials=0, gamma=0.8,
    param_defaults=None, policy="defaults",
    tracking_uri=None, experiment_name="hpo_template", model_name=None,
    promotion_margin=0.0, allow_no_baseline=False, data_label=None,
    max_concurrent_trials=4, resources_per_trial=None,
    grace_period=10, reduction_factor=3,   # ASHA; today's config.py defaults
)
```
- `HPOSearchCV(BaseEstimator, MetaEstimatorMixin)`. `__init__` only stores arguments (scikit-learn convention), so `get_params`/`set_params`/`clone` work.
- All validation happens in `fit`, before anything is recorded.
- `parents` holds run ID strings only. Any other entry fails at `fit`, before anything is recorded, with the hint to pass `search.parent_run_id_`. Fitted searches are not accepted because `clone` recurses into list parameters and would replace a fitted parent with an unfitted copy, breaking `clone`, nested CV and meta-estimators. Seeds are always read from the tracking store, so chained searches in one process and searches from earlier processes behave identically.
- `tracking_uri=None` resolves as the CLI did: `MLFLOW_TRACKING_URI`, else `sqlite:///./mlruns/mlflow.db`.
- `random_state` seeds the Optuna sampler. A separate integer refit seed is derived from it once per fit, or generated from fresh entropy when it is `None`, and retained for post-fit promotion. Trial estimators keep their own configured randomness. For the best-estimator refit and both promotion refits, the common refit seed is applied to every deep parameter named `random_state` after the resolved config is applied. This makes the realized seed identical even when the estimator default is `None` or a trial config searched `random_state`. The parent run records the seed as `refit_random_state`; registered configs include the applied value.
- `return_train_score=True` adds `mean_train_score`/`split*_train_score`, computed only for single-fit trials (stepwise trials report validation only).

**D2. `fit(X, y=None, groups=None)` keeps the D11 order, in `search.py`:**
1. Validate parameters, then `cv_ = check_cv(cv, y, classifier=is_classifier(estimator))` and `scorer_ = check_scoring(estimator, scoring)`. Build the scorer description (D7); this is best-effort and never fails. For fresh and warm sessions, check `param_distributions` and `param_defaults` names against `clone(estimator).get_params(deep=True)` and validate declared defaults against their distributions. Greedy sessions only require that the supplied definitions can be serialized for provenance; semantic name/default/bounds checks are skipped. Require `grace_period >= 1`, `grace_period <= max_iter` and `reduction_factor >= 2` (checked whether or not pruning is on). If `enable_pruning`, require `StepwisePipeline.supports_steps()` **and** `cv_.get_n_splits(X, y, groups) == 1`. Otherwise fail, naming the final estimator or the fold count, with the hint "use `enable_pruning=False` with cross-validation".
2. Materialize folds: `folds = list(cv_.split(X, y, groups))`. Folds are computed once, on the driver, so every trial and the promotion refit use identical folds. Then compute the fold digest (D7) and the training data digest (D6).
3. Open the parent run. From here on, a failure marks it FAILED.
4. If `model_name` is set, check champion runnability, including the identity (D8).
5. Load parents and select seeds: warm uses the compatibility rules (D5); greedy takes configs verbatim (D5).
6. Tune (D3). Then the trials table and child-run tagging (existing `tracking`). If no trial completed, fail here (the parent run is marked FAILED), whether or not `refit` is set.
7. If `refit`, fit the best completed config on all of `X` (with its training length for stepwise trials) as `best_estimator_`. After applying the trial config, apply the session's common refit seed to every deep `random_state` parameter and retain the resulting resolved config for possible registration.
8. Finish the parent run. Fitted attributes are set only after this.

The fitted search retains `X`, `y`, `groups` and the materialized folds in a private attribute (`_fit_data`) for `promote` (D8). This departs from the scikit-learn habit of not keeping training data: a pickled fitted search is as large as its data. That is acceptable at the template's small-data scope, and the README says so.

**D3. Trial execution** (`trainable.run_trial`, replacing `lightgbm_trial`):
- `X`, `y` and `folds` go to workers through `tune.with_parameters` (the Ray object store).
- The trial builds `est = clone(estimator).set_params(**config)`.
- Single-fit trials fit and score each fold, then send one report: `{"score": mean, "split_scores": [...], "outcome": "completed"}`.
- Stepwise trials (pruning on, so exactly one fold; not greedy) call `est.fit_steps(X_tr, y_tr, X_val, y_val, scorer=…, max_steps=max_iter, on_step=report)`. `on_step(step, score, best_step)` calls `tune.report({"score": score, "steps": step, "best_step": best_step})` directly, **from inside LightGBM's own callback**, exactly as the current `_report_each_round` does. The final report carries the best score and `outcome="completed"`. The existing best-so-far-on-final-step rule and `SystemExit` handling (ASHA raises inside `tune.report`, which unwinds out of LightGBM's `fit`) move here unchanged; the final step is the smaller of the estimator's own length and `max_iter`. A trial ended by `SystemExit` is completed if it reported `max_iter` steps, else pruned. A trial that ends on its own (its estimator's length or patience) is completed.
- Greedy sessions with pruning enabled use the stepwise path for its early stopping and training length, under FIFO (never pruned).
- The tune metric is `"score"` with `mode="max"`, because scorers are greater-is-better.
- `TrialRecorder` and outcome classification switch from `boosting_rounds`/`best_iteration` to `steps`/`best_step`, with the same logic.
- Scheduler: ASHA (`max_t=max_iter`, `grace_period`, `reduction_factor`) only when `enable_pruning` and mode ≠ greedy; otherwise FIFO.
- Resources: `tune.with_resources(trainable, resources_per_trial)` when given. `max_concurrent_trials` feeds the existing `ConcurrencyLimiter` / `BasicVariantGenerator(max_concurrent=…)`.

**D4. `StepwisePipeline(Pipeline)`, on a single split.**
- `supports_steps()` is true iff the final estimator is a `lightgbm.LGBMModel` or has `partial_fit`.
- **`fit_steps(X_tr, y_tr, X_val, y_val, *, scorer, max_steps, on_step)`:**
  1. `pre = self[:-1].fit(X_tr, y_tr)`, so preprocessing is fitted on the training split only;
  2. `Xt_tr = pre.transform(X_tr)`, `Xt_val = pre.transform(X_val)`;
  3. train the final estimator in steps.
- **LightGBM finals:** the final estimator's parameters are left as configured, so a fixed or searched `n_estimators` is honored; `final.fit(Xt_tr, y_tr, callbacks=[cb])`. The callback raises `EarlyStopException` once `max_steps` rounds are done, so a run lasts at most `min(n_estimators, max_steps)` rounds. `max_iter` is ASHA's budget (`max_t`); overriding `n_estimators` with it would silently discard a searched value. After each round `cb` scores the round and calls `on_step`. The flow is callback-driven, with no threads, queues or lockstep. This is today's mechanism, now with the user's scorer.
- **`partial_fit` finals:** a loop of at most `max_steps` passes (these estimators have no length of their own). Each pass is `partial_fit(Xt_tr, y_tr, classes=…)` (`classes=np.unique(y)` on the first call for classifiers), then a score, then `on_step`.
- **Scoring a step with the real scorer:**
  - For LightGBM, a small `_StepView` estimator wraps `(pre, booster, iteration, classes_)`. It transforms raw input through `pre` and evaluates `booster.predict(Xt, num_iteration=i+1)`. For regressors, `predict` returns that raw prediction. For classifiers, `raw` is the probability output: binary `predict_proba` returns `np.column_stack((1.0 - raw, raw))`; multiclass `predict_proba` returns the probability matrix unchanged. Classifier `predict` selects `argmax(predict_proba, axis=1)` and indexes `classes_`, returning original labels rather than probabilities or encoded integers. Probability columns therefore always follow `classes_`. It sets `classes_ = np.unique(y_tr)` (LightGBM's own label order) and subclasses `ClassifierMixin`/`RegressorMixin` to match the final estimator. Then `scorer(view, X_val, y_val)` works with any supported scorer, the same way it works on fitted estimators.
  - For `partial_fit` finals, `scorer(self, X_val, y_val)` scores the pipeline directly.
- **Early stopping:**
  - Patience is applied to the scorer value, using the final estimator's configured LightGBM early-stopping rounds (`early_stopping_round` or its aliases, read from `get_params()`), if set. The callback raises `lightgbm.callback.EarlyStopException` when patience runs out.
  - LightGBM's own metric-based early stopping is not used during stepping, so validation and patience use one metric: the scorer.
  - `partial_fit` finals stop at `max_steps`.
- **Training length.** `fit_with_length(X, y, n_steps)` fits the preprocessing, then:
  - LightGBM: `set_params(n_estimators=n_steps)` with early stopping removed, then `fit`;
  - `partial_fit` finals: `n_steps` passes.

  Used by the refit (D2.7) and by promotion.
- **Plain `fit`/`predict`** are inherited unchanged, which satisfies the "same as a pipeline" requirement.
- **Not stepwise:** `CalibratedClassifierCV` and other meta-estimator finals. That's the documented limitation; they run with `enable_pruning=False`.
- **Deferred:** pruning under multi-fold CV (fold-mean reports, possibly every k rounds, with folds advancing in lockstep) is left to a later change. The single-split requirement keeps this change free of that synchronization.

**D5. Search space and compatibility** (`space.py` rewritten over Optuna distributions):
- Ray's `OptunaSearch` takes a `{name: BaseDistribution}` dict directly, so `to_tune` conversion is dropped. `_StartupTPESampler` and `points_to_evaluate` seeding are unchanged.
- **Fingerprint:** SHA-256 of the canonical JSON `{name: distribution_to_json(d)}` plus `param_defaults`. The parent run's `space_definition` tag stores the same JSON. `compare`/`check_compatibility` move to distribution kinds: Float, Float(log), Int and Categorical, with `step` and `log` as part of the type, so a change in either counts as removed and added.
- **Warm:** the existing rules. Each drop of an out-of-space seed also emits `warnings.warn(SeedDroppedWarning(...))`, naming the parent, trial and hyperparameter.
- **Greedy:** skips semantic space validation, compatibility checks and defaults. The supplied distributions are still serialized for the provenance fingerprint, but unknown names, out-of-distribution defaults and changed bounds do not constrain the session. The selected configs are checked only with `clone(estimator).set_params(**config)` before tuning; the first `ValueError` fails the session, naming the parameter. Champion configs follow the same verbatim estimator check rather than current-space runnability (D8). Seed selection (percentiles, age discount, dedup, top-n) is unchanged apart from bypassing the space filter.
- **Legacy parent sessions** (old `Param` dicts in `space_definition`) are read through a converter to distributions. Their bare names (`learning_rate`) usually won't match pipeline names (`model__learning_rate`), so warm falls back to fresh with that reason. This is documented.

**D6. Data provenance through MLflow datasets** (`data.py` reduced to the digest and dataset logging, plus `split.py`).
- **Digest:** `digest = sha256(X, y, groups)`, over the data only. CV and scorer are not part of it: an MLflow dataset digest identifies data, so the same rows show up as the same dataset whatever the split or metric. Both are recorded separately on the parent run (D7).
  - `X` (converted to a DataFrame if it's an array) and `y`/`groups` are hashed with `pd.util.hash_pandas_object(index=False)` **in the given order**, over every row and column, plus column names and dtypes.
- **Logging:** `mlflow.data.from_pandas(df, targets=<target col>, name="training", digest=digest)`, where `df` is `X` joined with `y`. Arrays go through `from_numpy(..., digest=…)`. The dataset is attached with `client.log_inputs(parent_run_id, [DatasetInput(ds._to_mlflow_entity(), tags=[context="training"])])`. The digest is also logged as the `data_version` param, so the trials table and version tags can reference it. Test data uses `name="test"` and `context="test"`; its digest is computed the same way.
  - Checked in this environment: `from_pandas`/`from_numpy` accept `digest=`, and `MlflowClient.log_inputs(run_id, datasets=…)` exists.
  - MLflow's default digest only hashes leading rows (and only string or numeric columns), which is why ours is supplied.
- **Why keep it at all:** nothing in the template decides anything from it. Seeds are ranked within each session; promotion refits and scores on the current data. It is provenance (which data a session tuned on and a champion was tested on), now in MLflow's standard place and UI. Order-sensitivity is a property of the hash: order can change folds.
- The feature schema comes from the DataFrame dtypes (MLflow datasets also record a schema); arrays record `x0..xn`.
- **`temporal_split(df, time_col, window)`** returns `(earlier, recent)`. It reuses today's int/`DateOffset` window logic and empty-side errors.

**D7. Tracking** (`tracking.py` mostly kept):
- The parent run logs `n_seeds`, `n_startup_trials`, `n_trials`, `gamma`, `enable_pruning`, `max_iter`, `grace_period`, `reduction_factor`, `scorer`, `direction` (always `maximize`, so `seeds.py` keeps reading each parent's direction and legacy minimize parents still rank correctly), `cv`, `cv_folds_digest`, `n_splits`, `estimator_identity`, `refit_random_state`, the space definition and fingerprint, the data version and label, and the feature schema.
- **CV description:** the splitter's class (`module:qualname`, or `iterable` for explicit splits) as `cv`, and `cv_folds_digest` = SHA-256 over every fold's train and validation index arrays, in order. Splitters have no `get_params`, and a shuffled splitter without a seed yields different folds each run, so the materialized folds are the only reliable record.
- **Scorer description** (best-effort, never rejected): canonical JSON with type tags and sorted keys. `scoring=None` → `{"kind": "estimator_score"}`; a string → `{"kind": "named", "name": …}`; a scorer object → its score function, sign, response method and kwargs. Functions are named `module:qualname`. When the qualname contains `<lambda>` or `<locals>`, that name is ambiguous, so it is extended with a SHA-256 of the function's bytecode, constants, defaults and closure cell values (encoded the same way). `functools.partial` records its function, args and keywords; callable instances record their type and instance state. Values the encoder cannot represent (it handles JSON primitives, mappings, sequences and NumPy scalars/arrays) are recorded as `{"unserializable": "<module:qualname of the type>"}`, and the run is tagged `scorer_description_complete=false`. The session runs normally.
- The parent run is set FINISHED at the end of `fit`. `score` and `promote` log afterwards through `MlflowClient` (MLflow accepts logging to terminated runs):
  - `score` logs a `test_score` metric (with step = call count), plus the test dataset input (D6) and a `scorer` tag;
  - `promote` logs today's promotion params, plus the test dataset input if that same test digest was not already logged by `score`.
- A score failure sets `hpo.score_error`, leaves the parent FINISHED and re-raises. A promote failure sets `hpo.promotion_error`, leaves the parent FINISHED and re-raises.
- `cv_results_` is built from the trials rows: scikit-learn keys plus `outcome`, `training_length`, `seed_source`.

**D8. Promotion (`promotion.py` over estimators):**
- `promote(X_test, y_test)` requires a fitted search with `refit`, a `model_name`, and no earlier promotion by this instance. Refits use the retained `_fit_data` (D2); training data is never passed again.
- The challenger is `best_estimator_`: already refit on `X` with the session's training length and common refit seed, so it isn't refit again. Its resolved config includes the applied seed.
- The champion is `get_champion` (config plus `estimator_identity` tag; a missing tag means `legacy-lightgbm`). Identity equality is required in every mode. Fresh and warm runnability uses the existing current-space name and defaults rules. Greedy runnability instead applies the complete recorded champion config verbatim to `clone(estimator).set_params(**config)`, with no current-space name, default, bound or choice checks. Both checks run before tuning and again at promotion; `allow_no_baseline` bypasses an unrunnable baseline as before.
- The champion refit starts from `clone(estimator).set_params(**filled)`, then applies the session's common refit seed to every deep `random_state` parameter. The challenger and champion therefore use identical realized seeds at corresponding parameters even when either original config contained `None` or a searched seed. The resolved config stored for registration includes the applied seed.
- For training length:
  - when the session used stepwise training (pruning on, single split): `fit_with_length`, using the trial row's best step when the config was a trial here, else the best step of a `fit_steps` run on the session's single split;
  - otherwise (including stepwise pipelines in sessions without pruning): `fit`.
- Both are scored with `scorer_` on the test data. `beats` becomes `challenger - champion > margin`.
- Registration: `mlflow.sklearn.save_model` → `log_artifacts` → `register_model` → version tags: actual resolved config, estimator identity, scorer, data version, test data version, session, scores, decision. Then the alias moves, all under the existing per-model `FileLock`.
- **Identity:** a canonical JSON of the structure. For pipelines: `[(step_name, "module:qualname" of the step's type)]`, recursing into nested pipelines. Otherwise the type's `module:qualname`. The module is included so a user class that shares a name with a library class (e.g. `RandomForestRegressor`) is a different identity. Fixed constructor arguments are excluded, as `fixed_params` was before.

**D9. Classification** needs no template encoding:
- `classes_` is delegated from `best_estimator_`.
- Scorers handle probabilities and labels.
- `check_cv` stratifies integer `cv` for classifiers.
- Registered `mlflow.sklearn` models predict original labels.
- `_StepView` reproduces LightGBM's label order for step scoring.

**D10. Removal.**
- Deleted: `cli.py`, `config.py` (its `MetricConfig`/`UserConfig`/`SessionSettings`), the repo-root `user_config.py`, and the `[project.scripts]` entry.
- `session.py` is folded into `search.py`.
- Tests `test_cli.py`/`test_config.py` are replaced by `test_search.py`/`test_stepwise.py`. The others are adapted.

## Risks / Trade-offs

- [Pruning only on a single split may surprise CV users] → A clear error at `fit` time with the fix. README explains ASHA's usual single-split setting. CV pruning is a planned follow-up.
- [`SystemExit` from ASHA must unwind out of LightGBM's scikit-learn `fit` cleanly] → It does today through `lgb.train`. The scikit-learn `fit` wraps the same training loop. A test asserts that a pruned trial is recorded as pruned, not failed.
- [`_StepView` depends on how scorers call `predict`/`predict_proba` and read `classes_`] → Tests cover `roc_auc`, `neg_log_loss`, `f1_macro`, `accuracy` and `neg_root_mean_squared_error` through the view, against the same scorer on a fully fitted LightGBM estimator at the same round (they must be equal). Binary and multiclass tests use original string labels and assert probability shape/order as well as predicted labels.
- [A common refit seed overrides a searched `random_state` during refits] → Trials still use their sampled configs, but fair promotion requires identical realized seeds. The parent run logs the common seed and each registered version stores the actual resolved config, making any difference from the trial config explicit.
- [Custom scorer state may not be serializable] → The description is best-effort: unrepresentable values are marked and the run is tagged incomplete, never rejected. It is provenance only.
- [A fitted search retains its training data] → Needed by `promote`; documented, and acceptable at the small-data scope.
- [Per-step scoring predicts on the validation rows every round] → Acceptable for the small-data target. Documented.
- [Breaking change for existing users and their tracking stores] → Documented migration. Old parents warm-start into fresh (name mismatch). Old champions are `legacy-lightgbm`, so they are not runnable: use `allow_no_baseline=True` once, or a new `model_name`.
- [Sending large `X` to the Ray object store per session] → Same as today's `PreparedData`. Small-data scope.
- [MLflow dataset APIs may change across MLflow 3.x minor versions] → The pinned `mlflow>=3.18,<4` range, plus a test that reads the dataset inputs back from the run.
- [The set-aside changes drift] → The proposal lists them. After this lands, each is either revised onto the API (storage, cluster) or closed (adapters, holdout, classification are absorbed).

## Migration Plan

1. Land this change. README and demo are rewritten together with the code.
2. For each set-aside change: revise it onto the API (`add-artifact-storage-uris`, `configure-trial-resources` → constructor parameters and preflights), or close it (`add-model-adapters`, `add-holdout-and-validation-strategies`, `add-classification` are superseded; any leftovers, such as stratified partial holdout helpers, become small follow-ups).
3. Optionally reintroduce a CLI over `HPOSearchCV`.

Rollback: revert the change. Tracking stores written by the new API carry new param names, and the old code would not read them as parents.

## Open Questions

- Whether `return_train_score` should also be supported for stepwise trials (train scores at the best step). It is deferrable, and doesn't change specs or tasks beyond one optional test.
