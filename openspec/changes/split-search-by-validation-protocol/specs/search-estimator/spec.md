# Spec Delta

## MODIFIED Requirements

### Requirement: Search estimator construction
The system SHALL provide a holdout search and a cross-validation search, each constructed from an estimator, a mapping of hyperparameter names to Optuna distributions, and keyword parameters for validation, scoring, trial budget, refit, randomness, mode, parent sessions, seed counts, age discount, compatibility policy, tracking, promotion, data label and concurrency. Parameters SHALL follow the names of Optuna's scikit-learn search estimator wherever they overlap.

#### Scenario: Familiar construction
- **WHEN** a user constructs the cross-validation search with a pipeline, distributions for `model__learning_rate` and `model__num_leaves`, `cv=3`, `scoring="neg_root_mean_squared_error"` and `n_trials=20`
- **THEN** construction succeeds without touching the data, Ray or the tracking store

#### Scenario: Holdout construction
- **WHEN** a user constructs the holdout search with a stepwise pipeline, the same distributions, `validation=0.2`, `scoring="neg_root_mean_squared_error"` and `n_trials=20`
- **THEN** construction succeeds without touching the data, Ray or the tracking store, and pruning is enabled

### Requirement: Cross-validation follows scikit-learn
The cross-validation search's `cv` parameter SHALL accept everything scikit-learn's cross-validation resolution accepts: an integer, a splitter object, or an iterable of train/validation index pairs. Groups passed to `fit` SHALL reach group-aware splitters. Each trial's validation score SHALL be the mean of its per-fold scores. An integer `cv` with a classifier SHALL use stratified folds, as in scikit-learn.

#### Scenario: Group-aware splitter
- **WHEN** a cross-validation search uses a group k-fold splitter and `fit` receives a groups array of site IDs
- **THEN** in every fold, all rows of a site are on the same side

#### Scenario: Per-fold mean
- **WHEN** a cross-validation search with `cv=5` is fitted
- **THEN** each trial's validation score is the mean of its five per-fold scores, and `cv_results_` holds five per-split score columns

#### Scenario: Single predefined split
- **WHEN** a cross-validation search's `cv` is a predefined split marking the last month as validation
- **THEN** each trial trains on the other rows and is scored on the last month only, without pruning

## ADDED Requirements

### Requirement: Pruning parameters only on the holdout search
The holdout search SHALL take the pruning switch (default enabled), the step budget (default 1000) and the pruning schedule. It SHALL validate the step budget and schedule at `fit` whether or not pruning is enabled. The cross-validation search SHALL NOT accept any of them. The package SHALL export only these two search estimators; the former single search estimator name SHALL no longer exist.

#### Scenario: Pruning parameter on the cross-validation search
- **WHEN** a user constructs the cross-validation search with `enable_pruning=True`
- **THEN** construction fails with Python's ordinary unexpected-keyword error

#### Scenario: Old name removed
- **WHEN** a user imports `HPOSearchCV` from the package
- **THEN** the import fails

#### Scenario: Invalid schedule with pruning disabled
- **WHEN** a holdout search with pruning disabled and a reduction factor of 1 is fitted
- **THEN** fitting fails with an error naming the reduction factor, and nothing is recorded

### Requirement: Holdout validation split
The holdout search's `validation` parameter SHALL accept a fraction strictly between 0 and 1 (default `0.2`), a splitter yielding exactly one split, or an iterable holding exactly one train/validation index pair. A fraction SHALL take the last `ceil(fraction × n_rows)` rows, in the order given, as validation, computed so floating-point error never adds a row. A fraction SHALL never shuffle or stratify. Groups passed to `fit` SHALL reach a group-aware splitter.

#### Scenario: Trailing fraction
- **WHEN** a holdout search with `validation=0.25` is fitted on 400 rows
- **THEN** each trial trains on the first 300 rows and is scored on the last 100

#### Scenario: Fraction without floating-point drift
- **WHEN** a holdout search with `validation=0.07` is fitted on 400 rows
- **THEN** the last 28 rows are the validation rows

#### Scenario: Predefined validation split
- **WHEN** `validation` is a predefined split marking the last month as validation
- **THEN** each trial trains on the other rows and is scored on the last month only

#### Scenario: Single-split shuffle splitter
- **WHEN** `validation` is a shuffle splitter with one split
- **THEN** each trial is scored on that splitter's validation rows

#### Scenario: One explicit index pair
- **WHEN** `validation` is a list holding one pair of training and validation row indices
- **THEN** each trial trains on exactly those training rows and is scored on exactly those validation rows

#### Scenario: Group-aware holdout
- **WHEN** `validation` is a group shuffle splitter with one split and `fit` receives a groups array of site IDs
- **THEN** all rows of a site are on the same side of the split

### Requirement: Holdout validation rejects anything but one split
Fitting a holdout search SHALL fail before connecting to Ray or recording anything when `validation` does not resolve to exactly one split with a non-empty training side and a non-empty validation side, whatever form it takes. Integers of any type, booleans and `None` SHALL be rejected. A fraction combined with groups passed to `fit` SHALL be rejected. When the value would give several folds, the error SHALL point to the cross-validation search.

#### Scenario: Multi-fold splitter as validation
- **WHEN** a holdout search is fitted with `validation` set to a 5-fold splitter
- **THEN** fitting fails before anything is recorded, with an error stating that the holdout search needs exactly one split and that multi-fold validation uses the cross-validation search

#### Scenario: Integer validation
- **WHEN** a holdout search is fitted with `validation=5`, `validation=numpy.int64(5)`, `validation=True` or `validation=None`
- **THEN** fitting fails before anything is recorded, with an error stating that the value is not a valid holdout validation

#### Scenario: Fraction out of range
- **WHEN** a holdout search is fitted with `validation=1.0`
- **THEN** fitting fails before anything is recorded, with an error naming the valid range

#### Scenario: Empty side
- **WHEN** a holdout search with `validation=0.5` is fitted on 1 row
- **THEN** fitting fails before anything is recorded, with an error naming the empty side

#### Scenario: Predefined split with no training rows
- **WHEN** a holdout search is fitted with a predefined split that marks every row as validation
- **THEN** fitting fails before anything is recorded, with an error naming the empty training side

#### Scenario: Fraction with groups
- **WHEN** a holdout search with `validation=0.2` is fitted with a groups array
- **THEN** fitting fails before anything is recorded, with an error stating that a fraction ignores groups and that a group-aware single-split splitter is needed

### Requirement: Holdout results
A fitted holdout search SHALL expose the same results attributes as the cross-validation search, with one split: `cv_results_` SHALL hold a single per-split score column, and the standard deviation of validation scores SHALL be 0. With pruning enabled, a trial's validation score SHALL be the best score it reported at any step, and the refit SHALL train for that step's length.

#### Scenario: One split column
- **WHEN** a fitted holdout search's `cv_results_` is converted to a pandas DataFrame
- **THEN** it has a `split0_test_score` column, no `split1_test_score` column, and `std_test_score` is 0 in every row

#### Scenario: Best step score
- **WHEN** a holdout trial with pruning enabled completes after 60 steps, having reported its best validation score at step 40
- **THEN** its recorded validation score is the step-40 score and its training length is 40
