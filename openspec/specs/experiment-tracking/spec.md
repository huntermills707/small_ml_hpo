# experiment-tracking Specification

## Purpose

Defines what every tuning session records in the tracking store, so that sessions can be inspected, compared within a data version, and used as sources of seeds for later sessions.

## Requirements

### Requirement: One parent run per session
Every session SHALL create exactly one parent run in the tracking store. The parent run SHALL record:

- the requested mode and the mode actually run
- the reason for any fallback
- `n`, `m`, the budget and `gamma`
- the parent run IDs used for seeds
- the data version and data label
- the search-space fingerprint and definition
- the metric and its direction

#### Scenario: Warm session that fell back
- **WHEN** a warm session is forced to a fresh start
- **THEN** its parent run records the requested mode `warm`, the mode run `fresh`, and the reason for the fallback

### Requirement: Parent run status
A parent run SHALL be marked completed only when its session has finished every step, including promotion. A session that stops on an error SHALL mark its parent run as failed and record the error.

#### Scenario: Error during promotion
- **WHEN** a session fails at the promotion step
- **THEN** its parent run is marked failed, records the error, and cannot be used as a source of seeds

### Requirement: One child run per trial
Every trial SHALL be recorded as a child run nested under its session's parent run. Each child run SHALL record:

- the trial's config
- its validation metric at each reporting step and its final value
- the training length at which it stopped
- its outcome: completed, pruned or failed
- for seed trials, the seed's provenance

#### Scenario: Pruned trial recorded
- **WHEN** a trial is pruned after 40 training rounds
- **THEN** its child run shows outcome "pruned", its metric history up to round 40, and its config

### Requirement: Trials table on the parent run
When a session's trials finish, the system SHALL attach to its parent run a single trials table with one row per trial. Each row SHALL hold the trial's config, final validation metric, training length, outcome, data version and seed provenance.

#### Scenario: Table matches child runs
- **WHEN** a session ran 30 trials
- **THEN** its trials table has 30 rows, one per child run, with matching configs and outcomes

### Requirement: Seeds are read from trials tables
Seed selection SHALL read candidate trials from each parent session's trials table. A named parent session without a trials table SHALL be rejected with an error.

#### Scenario: Parent run without trials table
- **WHEN** a warm session names a parent run that has no trials table
- **THEN** the session is rejected with an error naming that run

### Requirement: Promotion outcome recorded
The parent run SHALL record the promotion outcome:

- the challenger's and the champion's test scores, when compared
- the margin
- the decision: challenger promoted, champion retained, first promotion, or promoted without baseline
- the registry version that became champion

#### Scenario: Champion retained recorded
- **WHEN** a session's comparison keeps the champion's config
- **THEN** its parent run records both test scores, the decision "champion retained", and the new champion version
