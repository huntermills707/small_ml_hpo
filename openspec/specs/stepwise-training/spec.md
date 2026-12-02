# stepwise-training Specification

## Purpose

Provides a pipeline that can train its final estimator step by step and report a validation score after each step, so that trials can be pruned and refits can reuse the best training length.

## Requirements

### Requirement: Stepwise pipeline
The system SHALL provide a pipeline type that behaves exactly like a scikit-learn pipeline for `fit`, `predict` and parameter handling, and additionally offers step-wise training on one training/validation split. Step-wise training SHALL fit the preprocessing steps once on the training rows, transform the training and validation rows, then train the final estimator in steps, reporting the validation score after each step.

#### Scenario: Same as a pipeline when fitted normally
- **WHEN** a stepwise pipeline and a plain pipeline with the same steps and parameters are fitted on the same data
- **THEN** their predictions are identical

#### Scenario: Validation rows never fitted
- **WHEN** step-wise training runs on a training split and a validation split
- **THEN** the preprocessing steps are fitted on the training split only

### Requirement: Supported step-wise final estimators
Step-wise training SHALL support these final estimators:
- LightGBM's scikit-learn estimators, one step per boosting round;
- any estimator with incremental fitting (`partial_fit`), one step per pass over the training rows.

Any other final estimator SHALL be reported as not step-wise.

#### Scenario: LightGBM rounds
- **WHEN** a stepwise pipeline ending in a LightGBM regressor with 300 estimators trains step by step under a step budget of 100
- **THEN** it reports one validation score per boosting round, up to 100

#### Scenario: Incremental estimator
- **WHEN** a stepwise pipeline ends in an estimator with incremental fitting
- **THEN** each step is one incremental pass over the training rows, followed by a validation score

#### Scenario: Calibrated classifier is not step-wise
- **WHEN** a stepwise pipeline ends in a calibration meta-estimator
- **THEN** the pipeline reports that it cannot train step by step

### Requirement: LightGBM classifier step semantics
The step-wise view of a LightGBM classifier SHALL expose scikit-learn classifier predictions rather than raw booster outputs. For binary classification, `predict_proba` SHALL return two columns containing the negative- and positive-class probabilities in `classes_` order. For multiclass classification, probability columns SHALL follow `classes_` order. `predict` SHALL convert class probabilities to original class labels.

#### Scenario: Binary string labels at a boosting round
- **WHEN** a stepwise LightGBM classifier trained on labels `"no"` and `"yes"` is scored at one boosting round
- **THEN** its step view returns two probability columns in `classes_` order and `predict` returns `"no"` or `"yes"`, matching a fully fitted scikit-learn LightGBM classifier at that round

#### Scenario: Multiclass probabilities at a boosting round
- **WHEN** a multiclass LightGBM step view is scored
- **THEN** its probability columns follow `classes_` order and its predictions are the original labels selected from those probabilities

### Requirement: Pruning requires step-wise training
Pruning SHALL be used only when it is enabled on the search and the estimator can train step by step. Enabling pruning with an estimator that cannot train step by step SHALL fail before anything is recorded, naming the final estimator. When pruning is not enabled, every trial SHALL be a single fit per fold and SHALL NOT be pruned.

#### Scenario: Pruning enabled on a plain pipeline
- **WHEN** a search with pruning enabled is fitted with a plain pipeline ending in a random forest
- **THEN** fitting fails with an error naming the random forest as not step-wise, and nothing is recorded

#### Scenario: Pruning with multi-fold cross-validation
- **WHEN** a search with pruning enabled is fitted with a 5-fold cross-validation
- **THEN** fitting fails before anything is recorded, with an error stating that pruning needs a single validation split and that cross-validation runs with pruning disabled

#### Scenario: Pruning on a single split
- **WHEN** a search with pruning enabled is fitted with a stepwise LightGBM pipeline and a predefined single validation split
- **THEN** each trial reports its validation score every boosting round, and poor trials can be pruned

#### Scenario: Pruning disabled
- **WHEN** a search with pruning disabled is fitted with a stepwise LightGBM pipeline
- **THEN** every trial trains with a single fit, and none is recorded as pruned

### Requirement: Step limit and early stopping
The search's maximum number of steps SHALL be the pruning scheduler's budget, not an estimator setting: the search SHALL NOT change the final estimator's parameters to impose it. Step-wise training SHALL end at whichever comes first: the final estimator's own configured length (for LightGBM, its number of estimators, fixed or searched), its own early-stopping setting measured on the validation rows, or the step budget.

#### Scenario: Searched number of estimators honored
- **WHEN** a trial's config sets LightGBM's number of estimators to 50 and the step budget is 100
- **THEN** the trial trains 50 rounds and is recorded as completed

#### Scenario: Step budget reached
- **WHEN** a LightGBM final with 300 estimators trains under a step budget of 100
- **THEN** training stops after round 100, the estimator's parameters are unchanged, and the trial is recorded as completed

#### Scenario: LightGBM early stopping
- **WHEN** a LightGBM final step sets 20 early-stopping rounds and the validation score stops improving after round 35
- **THEN** step-wise training stops at round 55 and records round 35 as the best step

### Requirement: Best step sets the training length
The step with the best validation score SHALL be recorded as the trial's training length. Every later refit of that config in a session that used step-wise training (the search's best estimator, and promotion refits) SHALL train its final estimator for that many steps.

#### Scenario: Refit uses the best step
- **WHEN** the best trial's best step was 37
- **THEN** the search's best estimator is refit with its final estimator trained for 37 steps
