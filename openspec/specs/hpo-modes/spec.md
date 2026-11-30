# hpo-modes Specification

## Purpose

Defines the three ways a tuning session can run (fresh, warm and greedy), the parameters that control each one, and the order and pruning rules for their trials.

## Requirements

### Requirement: Mode selection
The system SHALL run each session in exactly one of three modes: `fresh`, `warm` or `greedy`. Any other mode value SHALL be rejected before the session starts.

#### Scenario: Unknown mode
- **WHEN** a session is started with mode `hot`
- **THEN** the session is rejected with an error listing the valid modes, and nothing is recorded

### Requirement: Session parameters
Each session SHALL take a seed count `n`, a random-trial count `m` and a total trial budget. `fresh` SHALL require a budget of at least `m` and SHALL use no seeds. `warm` SHALL require at least one parent run and a budget of at least `n + m`. `greedy` SHALL require at least one parent run and SHALL ignore `m` and the budget.

#### Scenario: Warm budget too small
- **WHEN** a warm session is started with `n = 5`, `m = 10` and a budget of 12
- **THEN** the session is rejected with an error stating that the budget must be at least 15

#### Scenario: Warm without parent runs
- **WHEN** a warm or greedy session is started with no parent run IDs
- **THEN** the session is rejected with an error stating that parent runs are required

### Requirement: Trial ordering
Within a session the system SHALL run trials in this order: first the selected seed configs, then `m` configs sampled at random from the search space, then configs proposed by guided search until the budget is used. Guided search SHALL NOT begin until the seeds and the random trials have all been proposed.

#### Scenario: Fresh session ordering
- **WHEN** a fresh session runs with `m = 8` and a budget of 30
- **THEN** the first 8 trials are random samples and the remaining 22 are proposed by guided search

#### Scenario: Warm session ordering
- **WHEN** a warm session runs with 4 selected seeds, `m = 6` and a budget of 30
- **THEN** the first 4 trials are the seed configs, the next 6 are random samples, and the remaining 20 are proposed by guided search

### Requirement: Greedy runs only the seeds
A greedy session SHALL run exactly one trial per selected seed config and no other trials.

#### Scenario: Greedy session
- **WHEN** a greedy session selects 5 seed configs
- **THEN** exactly 5 trials run, one per seed config, and no random or guided trials run

### Requirement: Seeds are re-evaluated on current data
Every seed config SHALL be trained and scored on the current session's data. Scores recorded by earlier sessions SHALL NOT be reused as the score of any trial in the current session.

#### Scenario: Seed rescored
- **WHEN** a warm session seeds a config that scored 0.91 in a previous session
- **THEN** that config is trained again on the current data, and only its new score is used in the current session

### Requirement: Independent search per session
Each session SHALL start a new guided search. Guided search in a session SHALL learn only from trials run in that same session.

#### Scenario: Previous trials not reused
- **WHEN** a warm session follows a fresh session that ran 50 trials
- **THEN** the warm session's guided search is informed only by the warm session's own trials, including its re-run seeds

### Requirement: Training from scratch
Every trial SHALL train a new model from scratch. No trial SHALL start from the weights or trees of a model trained in an earlier trial or session.

#### Scenario: Seed config trained from scratch
- **WHEN** a seed config's earlier model is available in the tracking store
- **THEN** the trial ignores that model and trains a new one from the config alone

### Requirement: Pruning by mode
In `fresh` and `warm` sessions the system SHALL stop trials early when their validation metric, reported during training, is poor relative to other trials. In `greedy` sessions the system SHALL NOT stop any trial early on the basis of other trials' results.

#### Scenario: Poor trial pruned in a fresh session
- **WHEN** a trial in a fresh session reports a validation metric well behind the other trials at a pruning checkpoint
- **THEN** that trial is stopped and recorded as pruned

#### Scenario: No pruning in a greedy session
- **WHEN** a greedy session runs its seed configs
- **THEN** every trial trains until its own early-stopping rule or the training limit ends it, and none is recorded as pruned

### Requirement: Optimization metric and direction
Each session SHALL use one configured validation metric and an explicit direction, either `minimize` or `maximize`. Ranking, pruning, seed selection and promotion SHALL all use that metric and direction.

#### Scenario: Minimized metric
- **WHEN** the metric is RMSE with direction `minimize`
- **THEN** the best trial is the one with the lowest validation RMSE

### Requirement: Warm falls back to fresh when no seeds are usable
When a warm session ends up with no usable seed configs, or the search-space check requires a fresh start, the system SHALL run the session as `fresh` with the same `m` and budget and SHALL record that it fell back and why. A greedy session in the same situation SHALL fail with an error.

#### Scenario: Warm with every seed filtered out
- **WHEN** every candidate seed of a warm session falls outside the current search space
- **THEN** the session runs as fresh and records the fallback with the reason "no usable seeds"

#### Scenario: Greedy with no usable seeds
- **WHEN** a greedy session has no usable seed configs
- **THEN** the session fails before any trial runs, with an error stating why no seeds are usable
