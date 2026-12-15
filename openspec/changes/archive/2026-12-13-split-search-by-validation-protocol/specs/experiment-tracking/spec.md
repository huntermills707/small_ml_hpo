# Spec Delta

## ADDED Requirements

### Requirement: Validation protocol recorded
Every parent run SHALL record the session's validation protocol (`holdout` or `cv`) and whether pruning is enabled. Holdout sessions SHALL also record the step budget and pruning schedule, whether or not pruning is enabled. Cross-validation sessions SHALL record pruning as disabled and SHALL NOT record a step budget or schedule. The validation splitter SHALL be recorded under the same parameter for both protocols.

#### Scenario: Holdout session parameters
- **WHEN** a holdout session with `validation=0.2`, pruning enabled and `max_iter=200` completes
- **THEN** its parent run records protocol `holdout`, a fold count of 1, a splitter description naming the 0.2 fraction, pruning enabled, the step budget 200 and the pruning schedule

#### Scenario: Holdout session with pruning disabled
- **WHEN** a holdout session with pruning disabled completes
- **THEN** its parent run records protocol `holdout`, pruning disabled, and the step budget and pruning schedule

#### Scenario: Cross-validation session parameters
- **WHEN** a cross-validation session with `cv=5` completes
- **THEN** its parent run records protocol `cv`, a fold count of 5, pruning disabled, and no step budget or pruning schedule

### Requirement: Parents across protocols
A session of either protocol SHALL be usable as a parent of a warm or greedy session of either protocol, with seeds selected exactly as for a same-protocol parent.

#### Scenario: Holdout session seeded from a cross-validation parent
- **WHEN** a warm holdout session names a cross-validation session as its parent
- **THEN** its seeds are drawn from that parent and recorded with the parent's provenance

#### Scenario: Cross-validation session seeded from a holdout parent
- **WHEN** a warm cross-validation session names a pruned holdout session as its parent
- **THEN** its seeds are drawn from that parent's completed trials and recorded with the parent's provenance

#### Scenario: Greedy across protocols
- **WHEN** a greedy cross-validation session names a holdout session as its parent
- **THEN** it retrains exactly the parent's best configs on the current folds, and none is recorded as pruned
