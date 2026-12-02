# Spec Delta

## Purpose

Lets users tune their own models (including scikit-learn pipelines) through a small documented contract, with LightGBM as the default, and makes pruning depend on whether a model can report step-wise validation scores.

## ADDED Requirements

### Requirement: LightGBM is the default model
When the user config names no model, the system SHALL tune LightGBM using the existing fixed parameters, boosting-round limit and early-stopping settings, with the same trial behavior, recorded outcomes and promotion behavior as before models were pluggable.

#### Scenario: Existing config unchanged
- **WHEN** a session runs with a user config that sets `fixed_params`, `num_boost_round` and `early_stopping_rounds` and no model
- **THEN** trials train LightGBM, report per round, are pruned in fresh and warm sessions, and record the same metrics and training lengths as before for the same seed and data

### Requirement: User-supplied models
The system SHALL accept a model in the user config that provides a way to fit on training data with a hyperparameter config and return a validation score, predict on new rows, and save a fitted model for registration. A model lacking any of these SHALL be rejected when the configuration is loaded, with an error naming the missing capability.

#### Scenario: Custom model tuned
- **WHEN** the user config supplies a model providing fit, predict and save
- **THEN** sessions tune that model with the configured search space and register its refit as the champion

#### Scenario: Incomplete model rejected
- **WHEN** the supplied model provides no way to save a fitted model
- **THEN** configuration loading fails with an error naming the missing capability

### Requirement: Pruning follows step-wise reporting
A model that can train step by step, yielding a validation score after each step, SHALL be treated as prunable. A model without step-wise training SHALL be fitted once per trial, SHALL report one final score, and SHALL NOT be pruned in any mode.

#### Scenario: Step-wise model
- **WHEN** a fresh session tunes a model that yields a validation score after each step
- **THEN** each trial reports every step's score and poor trials can be pruned

#### Scenario: Single-fit model
- **WHEN** a fresh session tunes a model without step-wise training
- **THEN** each trial is fitted once, reports one score, and no trial is recorded as pruned

### Requirement: Best step sets the refit length
For a step-wise model, the step with the best validation score SHALL be recorded as the trial's training length, and promotion refits SHALL train for that many steps. A single-fit model SHALL record no training length and SHALL be refit by a single fit.

#### Scenario: Iterative refit length
- **WHEN** a step-wise trial's best validation score came at step 37
- **THEN** the trial records training length 37, and if its config is promoted the refit trains for 37 steps

### Requirement: Scikit-learn estimators and pipelines
The system SHALL accept any scikit-learn-compatible estimator, including a pipeline, as a model. Hyperparameters SHALL be addressed by the estimator's own nested parameter names (`step__param`). Each trial SHALL start from a fresh, unfitted copy of the supplied estimator.

#### Scenario: Pipeline component tuned
- **WHEN** the model is a pipeline with steps `scaler` and `model`, and the search space contains `model__max_depth` in `[2, 12]` and `scaler__with_mean` in `{true, false}`
- **THEN** each trial fits the pipeline with those values set on the corresponding steps

#### Scenario: Unknown parameter name
- **WHEN** the search space contains `model__no_such_param`
- **THEN** configuration loading fails with an error naming the parameter

### Requirement: Swappable pipeline steps
A categorical hyperparameter SHALL be able to choose a whole pipeline step by name, from a name-to-step mapping in the user config. The recorded config SHALL contain the step's name, not the step object. Hyperparameters addressing a step that the trial has replaced with `passthrough` SHALL be ignored for that trial.

#### Scenario: Scaler on or off
- **WHEN** the step choices map `standard` to a standard scaler and `none` to `passthrough`, and a trial draws `scaler = none` and `scaler__with_mean = true`
- **THEN** the trial fits the pipeline without a scaler, ignores `scaler__with_mean`, and records `scaler = none` in its config

### Requirement: Validation score for non-LightGBM models
For models other than the built-in LightGBM model, validation scores SHALL be computed with the session metric using the same scorers as promotion's test comparison. A session whose metric has no such scorer SHALL be rejected before anything is recorded.

#### Scenario: Pipeline scored by RMSE
- **WHEN** a pipeline model is tuned with metric `rmse` and direction `minimize`
- **THEN** each trial's validation score is the RMSE of its predictions on the validation rows

### Requirement: Thread count reaches the model
The per-trial CPU count SHALL be passed to the model, so it trains with that many threads. Thread settings fixed explicitly in the model's own configuration SHALL take precedence.

#### Scenario: Pipeline components use reserved CPUs
- **WHEN** a pipeline whose final estimator supports parallel jobs is tuned with 4 CPUs per trial and no explicit job count
- **THEN** that estimator trains with 4 parallel jobs

### Requirement: Model identity recorded
Every session SHALL record the identity of the model it tuned, and every registered champion version SHALL store the model identity it was trained with. Sessions and versions recorded before models were pluggable SHALL be treated as LightGBM.

#### Scenario: Identity on parent run and version
- **WHEN** a session tunes a pipeline ending in a random-forest regressor and its config is promoted
- **THEN** both the parent run and the new champion version record a model identity naming the pipeline's steps and estimator types
