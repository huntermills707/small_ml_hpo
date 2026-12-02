# Proposal

## Why

The template is driven by a CLI and a single `user_config.py` module, with its own vocabulary: a loader, a hook, `SplitConfig`, `Param` lists, LightGBM-only `fixed_params`, and metric names with a separate direction. The five planned extensions (storage, resources, model adapters, holdout/validation, classification) kept inventing more of that vocabulary. Each one diverged further from the scikit-learn interface that users already know and that is well tested. Users want the workflow to look like a scikit-learn search:
1. load data;
2. split it;
3. define a pipeline and a search space;
4. `fit` a search object;
5. score on held-out data;
6. inspect results.

Underneath, it keeps what makes the template valuable: Optuna TPE, Ray Tune execution, ASHA pruning, MLflow tracking, fresh/warm/greedy modes, and champion/challenger promotion.

## What Changes

- **New `HPOSearchCV` estimator.** Its signature follows `optuna_integration.OptunaSearchCV`:
  - `estimator`, `param_distributions` (Optuna distributions keyed by `step__param`);
  - `cv` (anything `sklearn.model_selection.check_cv` accepts);
  - `scoring` (a scikit-learn scorer string or object; greater is better);
  - `n_trials`, `enable_pruning`, `max_iter`, `refit`, `random_state`, `error_score`, `return_train_score`, `verbose`.

  It adds template parameters: `mode`, `parents` (parent run IDs, e.g. `s1.parent_run_id_`), `n_seeds`, `n_startup_trials`, `gamma`, `grace_period`, `reduction_factor` (ASHA, defaults 10 and 3 as today), `param_defaults`, `policy`, `tracking_uri`, `experiment_name`, `model_name`, `promotion_margin`, `allow_no_baseline`, `data_label`, `max_concurrent_trials`, `resources_per_trial`.
  - `fit(X, y, groups=None)` runs the session: seed selection, Ray Tune + Optuna + ASHA, MLflow parent/child runs, the trials table, then refit of the best config on all of `X` as `best_estimator_`.
  - Results use scikit-learn names: `best_params_`, `best_score_`, `best_estimator_`, `best_index_`, `cv_results_`, `n_trials_`, `scorer_`, `classes_`, plus `parent_run_id_`, `mode_run_`, `fallback_reason_`, `data_version_`.
  - `predict`, `predict_proba` and `transform` delegate to `best_estimator_`; `summary()` prints a session report.
- **Fit, then score.** `score(X_test, y_test)` returns the best estimator's test score (scikit-learn semantics) and logs it to the session's MLflow run. A scoring failure records `hpo.score_error` and re-raises without changing the completed parent run's status. `promote(X_test, y_test)` refits the current champion's config on the same `X` (the fitted search retains the data passed to `fit`, and its folds, for this), compares champion and challenger on the test data, registers the winner and moves the `champion` alias. Both test scores and the decision are logged.
- **Common refit seed.** One integer refit seed is derived from the search's `random_state`, or generated once when it is `None`. The best-estimator and promotion refits apply this same seed to every corresponding deep `random_state` parameter after applying their resolved configs. The seed is logged, and registered versions carry the actual resolved config including this seed.
- **`StepwisePipeline(Pipeline)`.** Adds `fit_steps(X, y, X_val, y_val, max_steps)`: it fits and transforms the preprocessing steps once, then trains the final estimator step by step and yields a validation score per step. Supported final estimators:
  - LightGBM's scikit-learn estimators (one step per boosting round);
  - any estimator with `partial_fit` (one step per epoch).

  The LightGBM step view adapts raw booster outputs to scikit-learn semantics: two probability columns for binary classification, class probabilities in `classes_` order for multiclass classification, and original labels from `predict`.

  `enable_pruning=True` requires a stepwise estimator **and a single validation split** (a `cv` yielding one split, e.g. `PredefinedSplit` or `ShuffleSplit(n_splits=1)`), which is how ASHA is normally used. `max_iter` is ASHA's step budget (`max_t`), not an estimator setting: the search never changes the final estimator's parameters, so a fixed or searched LightGBM `n_estimators` is honored, and stepwise training ends at the estimator's own length, its early stopping, or `max_iter`, whichever comes first. Pruning combined with multi-fold CV is rejected; CV runs unpruned. Pruning under CV (e.g. fold-mean checks every k rounds) is left to a later change. Without pruning, every trial is a single `fit` per fold. Final steps such as `CalibratedClassifierCV` are not stepwise; this documented limitation means they run unpruned.
- **Classification comes with scikit-learn:** classifiers, `predict_proba`, stratified CV objects, scorers like `roc_auc`/`neg_log_loss`/`f1_macro`, and calibration or threshold meta-estimators inside the pipeline. `classes_` is exposed, and registered models predict original labels.
- **Search-space handling.**
  - Warm sessions drop seed configs outside the current distributions with a Python warning (each drop is also recorded). Added and removed hyperparameters keep today's rules.
  - Greedy sessions ignore the search space: they skip distribution/default semantic validation and current-space champion name/default checks, and retrain the parents' best configs verbatim. Selected and champion configs still must have a compatible estimator identity and be accepted by the estimator's `set_params`.
- **Data provenance through MLflow datasets.** The template's custom data version is replaced by MLflow's standard dataset tracking: the data passed to `fit` and to `score`/`promote` is logged as MLflow dataset inputs (`training`, `test`), visible in the MLflow UI. Each dataset's digest is the template's full-content hash of the data alone (features, target, groups), because MLflow's default digest only samples leading rows. The CV and scorer are recorded separately on the parent run: the CV as its splitter plus a digest of the materialized folds, the scorer as a best-effort canonical description whose function names are unambiguous (anonymous and locally defined functions carry a code-and-closure fingerprint). Neither is ever a reason to reject a session. Nothing in the template made decisions from the old version; it was provenance only, and it remains provenance. Splitting is the user's job; a `temporal_split` helper is provided.
- **BREAKING:**
  - the `hpo` CLI, `user_config.py`, `UserConfig`/`SessionSettings`, the loader/hook/`SplitConfig` pipeline and the `Param` search space are removed;
  - the demo is rewritten on the API;
  - a CLI can be layered back on later.
- **Superseded plans.** This change precedes the five existing changes (`add-artifact-storage-uris`, `configure-trial-resources`, `add-model-adapters`, `add-holdout-and-validation-strategies`, `add-classification`). They are set aside, to be revised onto this API or dropped:
  - model adapters, validation strategies, and most of classification are absorbed here;
  - storage and cluster hardening remain to be revised.

## Capabilities

### New Capabilities
- `search-estimator`: the `HPOSearchCV` API (constructor, `fit`, results attributes, delegation, `score`, `summary`), scikit-learn conventions for CV, scoring and classification, and the parameters that replace the CLI and user config.
- `stepwise-training`: `StepwisePipeline.fit_steps`, the supported final estimators, scikit-learn-compatible LightGBM classification outputs, how pruning is enabled, and the non-stepwise fallback.

### Modified Capabilities
- `data-versioning`: the snapshot loader and preprocessing hook are removed. The temporal split becomes a user-callable helper. The data version becomes the full-content digest of MLflow dataset inputs logged for `fit` and `score`/`promote`; it covers the data only, no longer the split or scorer.
- `hpo-modes`:
  - session parameters are renamed (`n_trials`, `n_seeds`, `n_startup_trials`);
  - pruning requires `enable_pruning`, a stepwise estimator and a single validation split;
  - the metric becomes a scorer with greater-is-better.
- `search-space-compatibility`:
  - the definition becomes Optuna distributions plus `param_defaults`;
  - warm drops of out-of-space seeds emit warnings;
  - greedy no longer checks the space.
- `model-promotion`:
  - promotion is an explicit `promote` call on test data after `fit`, refitting on the training data retained by `fit`;
  - the challenger is the best completed trial under the scorer; `fit` fails if no trial completed;
  - refits use the data passed to `fit` and one common, recorded refit seed;
  - greedy champion runnability checks the estimator directly, not the current search space;
  - a training length applies only to stepwise models;
  - runnability includes the estimator's identity.
- `experiment-tracking`:
  - the parent run finishes after `fit`;
  - test scoring and promotion are logged to it afterwards;
  - scoring and promotion failures are recorded without changing its completed status;
  - the estimator identity, CV (splitter and fold digest), scorer (best-effort description), direction (`maximize`) and common refit seed are recorded;
  - child runs and the trials table record per-step scores and training length only for stepwise trials.
- `seed-selection`: candidates are ranked in each parent session's recorded direction; sessions recorded by the search estimator record `maximize`.
- `demo-snapshots`: the walkthrough uses the API; the sliding window and splits are done in the demo script.

## Impact

- **New:** `src/hpo_template/search.py` (`HPOSearchCV`), `stepwise.py` (`StepwisePipeline`), `split.py` (`temporal_split`).
- **Reworked:** `session.py` (logic moves into `HPOSearchCV.fit`), `trainable.py` (single-fit trial over CV folds, or a stepwise trial on one split), `tuning.py` (Optuna distributions, scheduler from `enable_pruning`), `promotion.py` (estimators, scorers, `promote`), `space.py` (Optuna distributions, JSON fingerprint, compatibility), `data.py` (full-content digest and MLflow dataset logging).
- **Removed:** `cli.py`, `config.py`, `user_config.py`, the `[project.scripts]` entry; tests for those are rewritten.
- **Kept:** `seeds.py` (seed selection), most of `tracking.py`.
- **Dependencies:** no new runtime dependency. Optuna distributions come from `optuna`, and `lightgbm` already ships its scikit-learn estimators. `optuna-integration` is *not* added; only its signature is mirrored.
- **Docs and demo:** README rewritten around the programmatic flow; `demo/` rewritten; the CI workflow is unchanged.
