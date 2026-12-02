# Spec Delta

## MODIFIED Requirements

### Requirement: Pruning by mode
In `fresh` and `warm` sessions the system SHALL stop trials early when their validation metric, reported during training, is poor relative to other trials, provided the model reports validation scores step by step. A model that is fitted once per trial SHALL NOT be pruned in any mode. In `greedy` sessions the system SHALL NOT stop any trial early on the basis of other trials' results.

#### Scenario: Poor trial pruned in a fresh session
- **WHEN** a trial of a step-wise model in a fresh session reports a validation metric well behind the other trials at a pruning checkpoint
- **THEN** that trial is stopped and recorded as pruned

#### Scenario: No pruning in a greedy session
- **WHEN** a greedy session runs its seed configs
- **THEN** every trial trains until its own early-stopping rule or the training limit ends it, and none is recorded as pruned

#### Scenario: Single-fit model never pruned
- **WHEN** a fresh or warm session tunes a model without step-wise training
- **THEN** every trial runs to completion or failure, and none is recorded as pruned
