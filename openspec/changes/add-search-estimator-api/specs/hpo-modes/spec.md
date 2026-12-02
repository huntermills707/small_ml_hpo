# Spec Delta

## MODIFIED Requirements

### Requirement: Session parameters
Each session SHALL take a seed count `n_seeds`, a random-trial count `n_startup_trials` and a total trial budget `n_trials`. `fresh` SHALL require `n_trials` of at least `n_startup_trials` and SHALL use no seeds. `warm` SHALL require at least one parent run and `n_trials` of at least `n_seeds + n_startup_trials`. `greedy` SHALL require at least one parent run and SHALL ignore `n_startup_trials`, `n_trials` and the search distributions.

#### Scenario: Warm budget too small
- **WHEN** a warm search is fitted with `n_seeds=5`, `n_startup_trials=10` and `n_trials=12`
- **THEN** fitting is rejected with an error stating that `n_trials` must be at least 15, and nothing is recorded

#### Scenario: Warm without parent runs
- **WHEN** a warm or greedy search is fitted with no parent run IDs
- **THEN** fitting is rejected with an error stating that parent runs are required

### Requirement: Pruning by mode
In `fresh` and `warm` sessions with pruning enabled (which requires a single validation split), the system SHALL stop trials early when their validation score, reported step by step during training, is poor relative to other trials. Sessions without pruning enabled SHALL NOT stop any trial early. In `greedy` sessions the system SHALL NOT stop any trial early on the basis of other trials' results, even with pruning enabled.

#### Scenario: Poor trial pruned in a fresh session
- **WHEN** a trial in a fresh session with pruning enabled reports a validation score well behind the other trials at a pruning checkpoint
- **THEN** that trial is stopped and recorded as pruned

#### Scenario: No pruning in a greedy session
- **WHEN** a greedy session with pruning enabled runs its seed configs
- **THEN** every trial trains until its own early-stopping rule or the step limit ends it, and none is recorded as pruned

#### Scenario: Pruning not enabled
- **WHEN** a fresh session runs without pruning enabled
- **THEN** every trial is a single fit, and none is recorded as pruned

### Requirement: Optimization metric and direction
Each session SHALL use one scorer for which greater values are better. Ranking, pruning, seed selection and promotion SHALL all use that scorer. Error metrics SHALL be used through their negated scorers or a scorer declared with greater-is-better false.

#### Scenario: Minimized metric
- **WHEN** the scorer is negated RMSE
- **THEN** the best trial is the one with the lowest validation RMSE

## ADDED Requirements

### Requirement: Pruning schedule
The pruning schedule SHALL be configurable on the search: the number of steps every trial runs before it can be pruned (default 10) and the reduction factor between pruning rungs (default 3). Invalid settings SHALL fail when `fit` is called, before anything is recorded.

#### Scenario: Minimum steps before pruning
- **WHEN** a fresh session with pruning enabled sets the minimum to 20 steps
- **THEN** no trial is pruned before it has reported 20 steps

#### Scenario: Invalid reduction factor
- **WHEN** a search is fitted with a reduction factor of 1
- **THEN** fitting fails with an error naming the reduction factor, and nothing is recorded
