# Spec Delta

## Purpose

Lets sessions tune, compare and promote classification models (binary and multiclass) with the same guarantees as regression: consistent label encoding, metrics with fixed meanings across validation and test, and checks that every scored set can be scored.

## ADDED Requirements

### Requirement: Task selection
The system SHALL accept a task of `regression` or `classification` in the user config. When none is set, the task SHALL be `regression` and behavior SHALL be unchanged. Under `classification`, a session SHALL be binary when there are two classes and multiclass when there are more.

#### Scenario: Default task
- **WHEN** a user config sets no task
- **THEN** the session runs as regression exactly as before

#### Scenario: Unknown task
- **WHEN** a user config sets task `ranking`
- **THEN** configuration loading fails with an error listing the valid tasks

### Requirement: Declared class list and encoding
Under `classification`, the system SHALL use the class list declared in the user config, or, when none is declared, the sorted distinct target values of the preprocessed snapshot. Labels SHALL be encoded by their position in that list. A target value not in a declared list SHALL fail the session before any trial runs, naming the value.

#### Scenario: Declared order fixes encoding
- **WHEN** the declared classes are `["low", "mid", "high"]`
- **THEN** `low`, `mid` and `high` are encoded as 0, 1 and 2 in every trial, refit and registered model

#### Scenario: Undeclared label
- **WHEN** the declared classes are `["no", "yes"]` and the snapshot contains the target value `maybe`
- **THEN** the session fails before any trial runs, with an error naming `maybe`

#### Scenario: Fewer than two classes
- **WHEN** the class list, declared or derived, has fewer than two entries
- **THEN** the session fails before any trial runs, with an error stating that classification needs at least two classes

### Requirement: Classification metrics
Under `classification`, the session metric SHALL be one of `log_loss`, `roc_auc`, `accuracy`, `f1` or `balanced_accuracy`. For multiclass tasks, `roc_auc` SHALL be the one-vs-rest macro average and `f1` the macro average. Probability metrics SHALL use the model's class probabilities; label metrics SHALL use the model's own class predictions. The same definition SHALL be used for validation scores and the test comparison.

#### Scenario: Multiclass F1
- **WHEN** a three-class session uses metric `f1`
- **THEN** every trial's validation score and the test comparison use the macro-averaged F1 of the model's predicted classes

#### Scenario: Regression metric under classification
- **WHEN** a classification session is configured with metric `rmse`
- **THEN** the session is rejected before anything is recorded, with an error listing the classification metrics

### Requirement: Metric direction must match the metric
The configured direction SHALL match the metric's natural direction: `minimize` for `log_loss`, `maximize` for the other classification metrics. A mismatch SHALL reject the session before anything is recorded.

#### Scenario: Maximizing log loss
- **WHEN** a session sets metric `log_loss` with direction `maximize`
- **THEN** the session is rejected with an error stating that `log_loss` must be minimized

### Requirement: Probability predictions
Under `classification`, every model SHALL provide class probabilities aligned to the full class list, including when a model was trained on data lacking some classes. A model that cannot provide probabilities SHALL be rejected when the configuration is loaded.

#### Scenario: Fold missing a class
- **WHEN** a training fold contains only classes 0 and 2 of a three-class task
- **THEN** the trial's probabilities for that fold still have three columns, with zero probability for class 1

#### Scenario: Classifier without probabilities
- **WHEN** a classification session supplies a scikit-learn estimator without probability predictions
- **THEN** configuration loading fails with an error stating that probabilities are required

### Requirement: Built-in LightGBM model follows the task
Under `classification`, the built-in LightGBM model SHALL train with the binary or multiclass objective and the class count that match the task, and SHALL predict the most probable class (probability ≥ 0.5 for the second class in binary tasks). A fixed objective or class count that conflicts with the task SHALL be rejected when the configuration is loaded. Its step-wise validation scores SHALL use the shared metric definition.

#### Scenario: Conflicting objective
- **WHEN** a three-class session's fixed parameters set objective `binary`
- **THEN** configuration loading fails with an error naming the conflicting objective

### Requirement: Calibration and threshold wrappers in pipelines
Under `classification`, a scikit-learn model MAY end in a calibration or decision-threshold meta-estimator. Its nested parameters SHALL be tunable like any other pipeline parameter. Label metrics SHALL reflect the wrapper's threshold, and probability metrics SHALL reflect its calibrated probabilities.

#### Scenario: Searched decision threshold
- **WHEN** the final stage is a fixed-threshold classifier and the search space contains `model__threshold` in `[0.1, 0.9]`
- **THEN** each trial's F1 is computed from predictions at that trial's threshold, and the champion's config records the threshold

#### Scenario: Calibrated classifier tuned
- **WHEN** the final stage is a calibrated classifier wrapping a random forest, and the search space contains `model__estimator__max_depth`
- **THEN** each trial fits the calibrated pipeline with that depth, and its log loss is computed from the calibrated probabilities

### Requirement: Registered scikit-learn classifiers predict original labels
Scikit-learn models SHALL be trained on the original target labels, so a registered scikit-learn champion predicts the original labels without decoding.

#### Scenario: String labels round-trip
- **WHEN** a pipeline is promoted in a session whose classes are `["no", "yes"]`
- **THEN** loading the registered model and predicting returns `"no"`/`"yes"` values

### Requirement: Scored sets must contain enough classes
When the metric needs both positive and negative examples to be defined (such as `roc_auc`), every validation fold and the test set SHALL contain at least two classes. Otherwise the session SHALL fail before any trial runs, naming the set.

#### Scenario: Test set with one class
- **WHEN** the metric is `roc_auc` and the held-out test rows all have class `no`
- **THEN** the session fails before any trial runs, with an error naming the test set

### Requirement: Stratified partial holdout
A partial holdout SHALL accept a stratify option under `classification`. When set, each class SHALL contribute its fraction of the declared new rows to the test set (rounded to whole rows). The selection SHALL still depend only on row contents, the class list and the fraction.

#### Scenario: Rare class kept in test
- **WHEN** a stratified holdout with fraction 0.5 applies to new rows containing 10 rows of class `defect` and 990 of class `ok`
- **THEN** the test set holds 5 `defect` rows and 495 `ok` rows, and repeating the session on the same snapshot selects the same rows

### Requirement: Task and classes in identity and data version
The task and the class list SHALL be part of the model identity, so a change in either between sessions forces a fresh start and makes an earlier champion not runnable. The class list SHALL also be part of the data version.

#### Scenario: Class added between sessions
- **WHEN** a warm session's class list adds `critical` to its parent session's `["low", "high"]`
- **THEN** the session runs as fresh, records a model change as the reason, and records a different data version from a session with the old class list on the same rows

### Requirement: Class list recorded on versions
Every registered version of a classification model SHALL record the task and the class list in encoding order, so that class indices output by a registered model (such as the built-in LightGBM model) can be mapped back to labels.

#### Scenario: Decoding the champion's output
- **WHEN** a user loads the LightGBM champion of a three-class session and its most probable class index is 2
- **THEN** the version's recorded class list maps index 2 to the third declared label
