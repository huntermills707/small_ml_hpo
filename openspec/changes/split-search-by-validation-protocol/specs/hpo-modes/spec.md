# Spec Delta

## MODIFIED Requirements

### Requirement: Pruning by mode
In `fresh` and `warm` holdout sessions with pruning enabled, the system SHALL stop trials early when their validation score, reported step by step during training, is poor relative to other trials. Sessions without pruning enabled, including every cross-validation session, SHALL NOT stop any trial early. In `greedy` sessions the system SHALL NOT stop any trial early on the basis of other trials' results, even with pruning enabled.

#### Scenario: Poor trial pruned in a fresh session
- **WHEN** a trial in a fresh holdout session with pruning enabled reports a validation score well behind the other trials at a pruning checkpoint
- **THEN** that trial is stopped and recorded as pruned

#### Scenario: No pruning in a greedy session
- **WHEN** a greedy holdout session with pruning enabled runs its seed configs
- **THEN** every trial trains until its own early-stopping rule or the step limit ends it, and none is recorded as pruned

#### Scenario: Pruning not enabled
- **WHEN** a fresh session runs without pruning enabled
- **THEN** every trial is a single fit, and none is recorded as pruned

### Requirement: Pruning schedule
The pruning schedule SHALL be configurable on the holdout search: the number of steps every trial runs before it can be pruned (default 10) and the reduction factor between pruning rungs (default 3). Invalid settings SHALL fail when `fit` is called, before anything is recorded.

#### Scenario: Minimum steps before pruning
- **WHEN** a fresh holdout session with pruning enabled sets the minimum to 20 steps
- **THEN** no trial is pruned before it has reported 20 steps

#### Scenario: Invalid reduction factor
- **WHEN** a holdout search is fitted with a reduction factor of 1
- **THEN** fitting fails with an error naming the reduction factor, and nothing is recorded
