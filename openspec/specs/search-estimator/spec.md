# search-estimator Specification

## Purpose

Provides a scikit-learn-style search estimator through which users run HPO sessions programmatically: construct it with an estimator and search distributions, fit it on their data, score it on held-out data, and inspect results, with the tuning, tracking, modes and promotion handled underneath.

## Requirements

### Requirement: Search estimator construction
The system SHALL provide a search estimator constructed from an estimator, a mapping of hyperparameter names to Optuna distributions, and keyword parameters for cross-validation, scoring, trial budget, pruning and its schedule, refit, randomness, mode, parent sessions, seed counts, age discount, compatibility policy, tracking, promotion, data label and concurrency. Its parameters SHALL follow the names of Optuna's scikit-learn search estimator wherever they overlap.

#### Scenario: Familiar construction
- **WHEN** a user constructs the search estimator with a pipeline, distributions for `model__learning_rate` and `model__num_leaves`, `cv=3`, `scoring="neg_root_mean_squared_error"` and `n_trials=20`
- **THEN** construction succeeds without touching the data, Ray or the tracking store

### Requirement: Scikit-learn estimator compatibility
The search estimator SHALL support scikit-learn's parameter protocol, so that getting, setting and cloning its parameters work. Parameter validation SHALL happen when `fit` is called, not at construction.

#### Scenario: Cloning
- **WHEN** a configured search estimator is cloned
- **THEN** the clone has equal parameters and no fitted state

#### Scenario: Invalid parameter detected at fit
- **WHEN** a search estimator constructed with mode `hot` is fitted
- **THEN** fitting fails with an error listing the valid modes, and nothing is recorded

### Requirement: Parent sessions by run ID
The `parents` parameter SHALL accept parent run IDs only. Any other entry, including a search estimator object, SHALL be rejected when `fit` is called, before anything is recorded, with an error pointing to the fitted search's parent run ID. Seed candidates SHALL always be read from the tracking store.

#### Scenario: Chaining searches in one process
- **WHEN** search `s2` is constructed with `parents=[s1.parent_run_id_]` after `s1` was fitted
- **THEN** `s2` reads its seed candidates from the tracking store record of `s1`'s parent run, and records that run as its parent

#### Scenario: Search object as parent
- **WHEN** a warm search is fitted with a search estimator object in `parents`
- **THEN** fitting fails with an error stating that parents are run IDs and naming `parent_run_id_`, and nothing is recorded

#### Scenario: Cloning a search with parents
- **WHEN** a search with parent run IDs is cloned
- **THEN** the clone has the same parent run IDs

### Requirement: Fit runs one session
Each call to `fit(X, y, groups=None)` SHALL run exactly one session on the given data, recorded in the tracking store as one parent run with one child run per trial and a trials table.

#### Scenario: Fresh session through fit
- **WHEN** a fresh search with `n_trials=12` is fitted
- **THEN** one parent run with 12 child runs and a 12-row trials table is recorded, and the fitted estimator exposes that parent run's ID

### Requirement: Cross-validation follows scikit-learn
The `cv` parameter SHALL accept everything scikit-learn's cross-validation resolution accepts: an integer, a splitter object, or an iterable of train/validation index pairs. Groups passed to `fit` SHALL reach group-aware splitters. Each trial's validation score SHALL be the mean of its per-fold scores. An integer `cv` with a classifier SHALL use stratified folds, as in scikit-learn.

#### Scenario: Group-aware splitter
- **WHEN** a search uses a group k-fold splitter and `fit` receives a groups array of site IDs
- **THEN** in every fold, all rows of a site are on the same side

#### Scenario: Single predefined split
- **WHEN** `cv` is a predefined split marking the last month as validation
- **THEN** each trial trains on the other rows and is scored on the last month only

### Requirement: Scoring follows scikit-learn
The `scoring` parameter SHALL accept a scorer name or object, with greater values better; if unset, the estimator's `score` method SHALL be used. Ranking, pruning, seed selection, challenger selection and promotion SHALL use this scorer. A scorer's configuration SHALL NOT be a reason to reject a session.

#### Scenario: Error metric as a scorer
- **WHEN** `scoring` is `neg_root_mean_squared_error`
- **THEN** `best_score_` is the negated RMSE of the best trial, and the best trial is the one with the lowest RMSE

#### Scenario: Custom scorer
- **WHEN** `scoring` is a scorer built from a user's cost function with greater-is-better false
- **THEN** trials are ranked by lowest cost

### Requirement: Refit of the best config
When `refit` is true (the default), `fit` SHALL finish by fitting the best completed trial's config on all of `X` and exposing it as `best_estimator_`. When the session used step-wise training, the refit SHALL train for the best trial's training length. When `refit` is false, `best_estimator_`, prediction, `score` and `promote` SHALL be unavailable.

#### Scenario: Prediction after fit
- **WHEN** a search with default `refit` has been fitted
- **THEN** `predict(X_new)` returns the predictions of the refit best estimator

#### Scenario: Refit disabled
- **WHEN** a search with `refit=False` is fitted and `predict` is called
- **THEN** an error states that refit is disabled

### Requirement: Results attributes
A fitted search estimator SHALL expose `best_params_`, `best_score_`, `best_index_`, `n_trials_`, `scorer_` and `cv_results_` with scikit-learn's meanings. `cv_results_` SHALL hold, per trial: its params, mean and standard deviation of validation scores, rank, per-split scores, outcome (completed, pruned or failed), training length, and seed provenance. It SHALL also expose the parent run ID, the mode requested and run, any fallback reason, and the training data's digest.

#### Scenario: Results as a table
- **WHEN** a fitted search's `cv_results_` is converted to a pandas DataFrame
- **THEN** it has one row per trial with `params`, `mean_test_score`, `std_test_score`, `rank_test_score`, `split0_test_score`, `outcome` and `seed_source` columns

### Requirement: Failed trials
A trial that raises SHALL be recorded as failed. With a numeric `error_score`, its score SHALL be that value and it SHALL NOT be eligible as best, as a challenger, or as a seed. With `error_score="raise"`, `fit` SHALL mark the session failed and re-raise the error. If no trial completes, `fit` SHALL fail and mark the session failed, whether or not refit is enabled.

#### Scenario: One trial fails
- **WHEN** one of 10 trials raises and `error_score` is NaN
- **THEN** 9 trials complete, the failed one is recorded with outcome failed, and `best_params_` comes from the completed trials

#### Scenario: No trial completes
- **WHEN** every trial of a session fails or is pruned
- **THEN** `fit` fails with an error, the parent run is marked failed, and the search exposes no fitted results

### Requirement: Test scoring
`score(X_test, y_test)` SHALL return the scorer's value for `best_estimator_` on the given data. Every call SHALL be logged to the session's parent run with the score, the scorer, and the test data as an MLflow dataset input with its full-content digest.

#### Scenario: Test score logged
- **WHEN** a fitted search's `score(X_test, y_test)` returns -41.2
- **THEN** the parent run records a test score of -41.2 with the scorer name, and the test data appears as a dataset input of that run

#### Scenario: Test scoring fails
- **WHEN** a fitted search's `score(X_test, y_test)` raises
- **THEN** the error is recorded in the parent run's `hpo.score_error` tag and re-raised, while the parent run remains completed

### Requirement: Prediction delegation
A fitted search estimator with refit enabled SHALL delegate `predict`, `predict_proba`, `decision_function` and `transform` to `best_estimator_`, where the best estimator supports them.

#### Scenario: Probabilities from the best classifier
- **WHEN** a search over a classifier pipeline is fitted and `predict_proba(X_new)` is called
- **THEN** the best estimator's class probabilities are returned, with columns in `classes_` order

### Requirement: Classification
The search estimator SHALL support classifiers and classification scorers. A fitted search over a classifier SHALL expose `classes_`. Models refit, scored or registered SHALL be trained on the original labels, and SHALL predict them.

#### Scenario: String labels end to end
- **WHEN** a classifier search is fitted on labels `"no"`/`"yes"`, promoted, and the registered champion is loaded
- **THEN** the loaded model predicts `"no"`/`"yes"` values

### Requirement: Session summary
`summary()` SHALL print the mode requested and run, any fallback reason, the data version and label, the trial counts by outcome, the best validation score, and, when available, the test score and the promotion decision.

#### Scenario: Summary after promote
- **WHEN** a search has been fitted and promoted, and `summary()` is called
- **THEN** the printout includes the mode, data version, completed/pruned/failed counts, best validation score, both test scores and the decision

### Requirement: Trial concurrency and resources
The search estimator SHALL accept a maximum number of concurrent trials and per-trial CPU and memory reservations, named as in Ray. Each trial SHALL reserve those resources, and no more trials than the maximum SHALL run at once.

#### Scenario: Two concurrent trials
- **WHEN** a search runs with `max_concurrent_trials=2` and `resources_per_trial={"cpu": 2}`
- **THEN** at most 2 trials run at once, each holding 2 CPUs
