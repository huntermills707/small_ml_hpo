# Spec Delta

## Purpose

Defines how the rows that are not held out for testing are divided for model selection during tuning (a single split or cross-validation folds), and how a trial's validation metric is computed from them.

## ADDED Requirements

### Requirement: Configurable validation strategy
The system SHALL accept a validation strategy in the user config that divides the non-test rows into training and validation parts. Supported strategies SHALL be a single split (a temporal window, a user-supplied single-split object, or a user function marking validation rows) and cross-validation with a user-supplied object producing two or more folds.

#### Scenario: Temporal window validation
- **WHEN** the validation strategy is a one-month temporal window and the non-test rows cover months 1 to 8
- **THEN** each trial trains on months 1 to 7 and is validated on month 8

#### Scenario: Validation window anchored at the temporal holdout
- **WHEN** the holdout is the most recent one-month window, the validation strategy is a one-month window, and the snapshot has months 1 to 7 and 9 but no month 8
- **THEN** the test set holds month 9, the validation set is empty, and the session fails before any trial runs, exactly as the legacy split behaves

#### Scenario: Single random split
- **WHEN** the validation strategy is a split using a single-split shuffle object with a 20% validation share
- **THEN** each trial trains one model on about 80% of the non-test rows and is validated on the rest

#### Scenario: Split and cross-validation kept distinct
- **WHEN** a split is configured with an object that produces 5 splits, or cross-validation with an object that produces 1
- **THEN** the session is rejected before any trial runs, with an error suggesting the other strategy

#### Scenario: Bare object as shorthand
- **WHEN** the user config sets the validation strategy to a bare 5-fold object
- **THEN** the session runs 5-fold cross-validation, and a bare single-split object runs as a split

#### Scenario: Cross-validation with five folds
- **WHEN** the validation strategy is cross-validation with a 5-fold object
- **THEN** each trial trains 5 models, each validated on a different fold of the non-test rows

### Requirement: Validation strategy fallback
When no validation strategy is configured, the legacy split configuration's validation window SHALL be used. If there is no legacy split configuration either, the session SHALL be rejected before anything is recorded.

#### Scenario: Legacy split configuration
- **WHEN** the user config sets only `split = SplitConfig(val_window=1, test_window=1)`
- **THEN** validation is a one-unit temporal window, exactly as before

#### Scenario: No validation strategy at all
- **WHEN** a group holdout is declared and neither a validation strategy nor a legacy split configuration is set
- **THEN** the session is rejected with an error stating that a validation strategy is required, and nothing is recorded

### Requirement: Group-aware validation
A split or cross-validation strategy SHALL accept an optional groups column. The column's values SHALL be passed to the split or CV object as groups. Group-aware splitters SHALL keep each group's rows on one side of every fold.

#### Scenario: Sites kept together
- **WHEN** the validation strategy is group k-fold cross-validation on column `site`
- **THEN** in every fold, all rows of a given site are either all in training or all in validation

### Requirement: Deterministic folds
For a splitter whose own output is deterministic, the fold assignment SHALL be determined only by the non-test rows' contents and the validation configuration. Loader row order SHALL NOT change it. Randomness inside a user-supplied splitter is the user's responsibility. When a time column is configured, the rows SHALL be ordered by time before splitting, so order-dependent splitters see chronological order.

#### Scenario: Shuffled loader output
- **WHEN** two sessions load the same snapshot with rows in different orders and the same cross-validation strategy
- **THEN** both sessions use identical folds and record the same data version

#### Scenario: Time-ordered splitter
- **WHEN** the validation strategy uses a time-series splitter and a time column is configured
- **THEN** every fold validates on rows later in time than all of that fold's training rows

### Requirement: Fold-mean metric reported per round
Under cross-validation, each trial of a step-wise model SHALL report, at every training step, the validation metric averaged across folds. A trial of a single-fit model SHALL report the fold-averaged metric once. Pruning, early stopping, trial ranking and challenger selection SHALL use this fold-mean metric. A step-wise trial's best step SHALL be the step with the best fold-mean metric.

#### Scenario: Pruning on the fold mean
- **WHEN** a fresh session uses 5-fold cross-validation
- **THEN** each trial reports one fold-mean metric per round, and pruning decisions compare trials on that value

#### Scenario: Single-fit model under cross-validation
- **WHEN** a scikit-learn pipeline is tuned with 5-fold cross-validation
- **THEN** each trial fits the pipeline once per fold, reports the mean of the 5 validation scores once, and is not pruned

### Requirement: Invalid folds rejected before trials
If any fold has no training rows or no validation rows, or the split or CV object cannot be applied to the non-test rows, the session SHALL fail before any trial runs, with an error naming the problem.

#### Scenario: Too few groups
- **WHEN** group k-fold with 5 folds is configured and the non-test rows contain only 3 distinct groups
- **THEN** the session fails before any trial runs, with an error stating that the CV object cannot produce the requested folds

### Requirement: Validation strategy recorded
The parent run SHALL record a description of the validation strategy, including whether it is a split or cross-validation, the split or CV object's type and parameters (or the function's name), any groups column, and the number of folds.

#### Scenario: Strategy visible on parent run
- **WHEN** a session uses group k-fold cross-validation with 5 folds on column `site`
- **THEN** its parent run records the kind cross-validation, the object's type, its parameters, the groups column `site` and a fold count of 5
