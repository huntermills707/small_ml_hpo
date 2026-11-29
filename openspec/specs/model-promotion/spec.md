# model-promotion Specification

## Purpose

Decides after each session whether the best new config replaces the current champion, by refitting both on the current snapshot and comparing them on test data that the search never saw.

## Requirements

### Requirement: Challenger selection
After a session's trials finish, the challenger SHALL be the completed trial with the best validation metric in the session's direction. If no trial completed, the session SHALL fail without any promotion.

#### Scenario: Best trial becomes challenger
- **WHEN** a session completes 25 trials and prunes 15
- **THEN** the challenger is the config of the completed trial with the best validation metric

#### Scenario: Nothing completed
- **WHEN** every trial in a session failed or was pruned
- **THEN** the session fails with an error, and the registry is unchanged

### Requirement: Refit on the current snapshot
The system SHALL refit both the challenger's config and the current champion's config on the current snapshot's training and validation sets combined. Each refit SHALL use a training length determined from the current snapshot's validation set. Both refits SHALL use the same random seed.

#### Scenario: Champion refit on new data
- **WHEN** the champion was registered from a session on an earlier data version
- **THEN** its config is trained again on the current snapshot before any comparison, and its earlier model is not used for the comparison

### Requirement: Comparison on held-out test data
The system SHALL score both refit models on the current snapshot's test set using the session's metric. The challenger SHALL be promoted only if it beats the champion by more than a configurable margin in the metric's direction. Otherwise the champion's config SHALL be retained.

#### Scenario: Challenger wins
- **WHEN** the direction is `minimize`, the margin is 0.5, the refit champion scores 42.0 and the refit challenger scores 41.0
- **THEN** the challenger is promoted

#### Scenario: Win within the margin
- **WHEN** the direction is `minimize`, the margin is 0.5, the refit champion scores 42.0 and the refit challenger scores 41.8
- **THEN** the champion's config is retained

### Requirement: A new champion version every session
Whichever config wins, the system SHALL register its refit model as a new version in the model registry and mark that version as the champion. A retained champion SHALL therefore still gain a new version trained on the current snapshot.

#### Scenario: Champion retained
- **WHEN** the champion's config wins the comparison
- **THEN** a new registry version holding the champion's config refit on the current snapshot becomes the champion, and the previous version keeps its history

### Requirement: First promotion
When the registry has no champion, the challenger SHALL be refit and registered as the champion without a comparison. The session SHALL record this as a first promotion.

#### Scenario: First session
- **WHEN** the first fresh session of a new project completes
- **THEN** its challenger is refit, registered and marked champion, and the session records the decision "first promotion"

### Requirement: Champion config must be runnable
The champion's config SHALL be considered runnable only if its hyperparameter names match the current search space, after any declared defaults are filled in under the `defaults` policy. Values outside the current bounds SHALL NOT make it unrunnable. If the champion's config is not runnable, the session SHALL fail with an error, unless the user explicitly allows promotion without a baseline.

#### Scenario: Champion uses a removed hyperparameter
- **WHEN** the champion's config contains a hyperparameter that the current space no longer has, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error naming the hyperparameter, and the registry is unchanged

#### Scenario: Promotion without a baseline allowed
- **WHEN** the champion's config is not runnable and the user has allowed promotion without a baseline
- **THEN** the challenger is refit, registered and marked champion, and the session records the decision "promoted without baseline"

#### Scenario: Champion value outside current bounds
- **WHEN** the champion's `learning_rate` lies outside the current, narrower range
- **THEN** the champion's config is still refit and compared

### Requirement: Runnability checked before tuning
The system SHALL check whether the champion's config is runnable before any trial runs, and SHALL check again at the promotion step.

#### Scenario: Forced fresh start with an unrunnable champion
- **WHEN** a warm session is forced to a fresh start because a hyperparameter the champion used was removed, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error naming the hyperparameter, and no trials are recorded

### Requirement: Champion version carries its full config
Every registered version SHALL store the complete resolved config used to train it, the data version it was trained on, the session that produced it, and both test scores from its comparison.

#### Scenario: Reading the champion's config
- **WHEN** a later session needs the current champion's config
- **THEN** the config is read in full from the champion version's own record, without consulting any trial
