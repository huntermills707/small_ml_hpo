# Spec Delta

## MODIFIED Requirements

### Requirement: Pruning requires step-wise training
Pruning SHALL exist only on the holdout search, enabled by default, and SHALL be used only when enabled and the estimator can train step by step. Enabling it with an estimator that cannot SHALL fail before anything is recorded, naming the final estimator and both ways out: disabling pruning or using the cross-validation search. Without pruning, including every cross-validation search, each trial SHALL be a single fit per fold and SHALL NOT be pruned.

#### Scenario: Pruning enabled on a plain pipeline
- **WHEN** a holdout search with pruning left at its default is fitted with a plain pipeline ending in a random forest
- **THEN** fitting fails before anything is recorded, with an error naming the random forest, `enable_pruning=False` and the cross-validation search

#### Scenario: Cross-validation search never prunes
- **WHEN** a cross-validation search with 5 folds is fitted with a stepwise LightGBM pipeline
- **THEN** every trial trains with a single fit per fold, and none is recorded as pruned

#### Scenario: Pruning with multi-fold cross-validation
- **WHEN** a holdout search with pruning enabled is fitted with `validation` set to a 5-fold splitter
- **THEN** fitting fails before anything is recorded, with an error stating that the holdout search needs exactly one split and that multi-fold validation uses the cross-validation search, which runs without pruning

#### Scenario: Pruning on a single split
- **WHEN** a holdout search with pruning enabled is fitted with a stepwise LightGBM pipeline
- **THEN** each trial reports its validation score every boosting round, and poor trials can be pruned

#### Scenario: Pruning disabled
- **WHEN** a holdout search with pruning disabled is fitted with a stepwise LightGBM pipeline
- **THEN** every trial trains with a single fit, and none is recorded as pruned
