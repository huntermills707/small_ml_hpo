# seed-selection Specification

## Purpose

Chooses the seed configs for warm and greedy sessions from user-specified previous sessions, ranking within each session so that scores from different data versions are never compared directly.

## Requirements

### Requirement: Explicit parent runs
Seed configs SHALL come only from the previous sessions the user names by ID. Each named session SHALL exist and SHALL have completed. Otherwise the new session SHALL be rejected before any trial runs.

#### Scenario: Unknown parent ID
- **WHEN** a warm session names a parent run ID that does not exist
- **THEN** the session is rejected with an error naming that ID

#### Scenario: Failed parent run
- **WHEN** a warm session names a parent session that is recorded as failed or still running
- **THEN** the session is rejected with an error naming that session and its status

### Requirement: Eligible trials
Only trials that completed in a parent session SHALL be candidates. Pruned and failed trials SHALL NOT be candidates.

#### Scenario: Pruned trial excluded
- **WHEN** a parent session holds 20 completed trials and 30 pruned trials
- **THEN** only the 20 completed trials are candidates

### Requirement: Within-run percentile score
Within each parent session, candidates SHALL be ranked by that session's recorded validation score in that session's recorded direction. Sessions recorded by the search estimator SHALL record the direction as greater-is-better; sessions recorded before it keep their recorded direction. Each candidate SHALL get a percentile score of `(count - rank + 1) / count`, where `count` is the number of candidates in that session and rank 1 is the best. Tied candidates SHALL share the better rank.

#### Scenario: Percentiles in one run
- **WHEN** a parent session has 4 candidates with distinct scores
- **THEN** their percentile scores, from best to worst, are 1.0, 0.75, 0.5 and 0.25

#### Scenario: Single candidate
- **WHEN** a parent session has exactly one candidate
- **THEN** that candidate's percentile score is 1.0

#### Scenario: Legacy parent with a minimized metric
- **WHEN** a parent session recorded before the search estimator minimized RMSE
- **THEN** its candidate with the lowest RMSE gets percentile score 1.0

### Requirement: Age discount
Each named parent session SHALL get an age by its start time among the named sessions: 0 for the most recent, then 1, 2 and so on. A candidate's effective score SHALL be its percentile score multiplied by `gamma ^ age`, where `gamma` is a user-set discount factor. A `gamma` outside the range `(0, 1]` SHALL be rejected.

#### Scenario: Discount applied
- **WHEN** `gamma = 0.8` and the best candidate of the second-most-recent parent session has percentile 1.0
- **THEN** its effective score is 0.8

#### Scenario: Order of IDs does not matter
- **WHEN** the same parent session IDs are given in a different order
- **THEN** each session's age and every effective score are unchanged

#### Scenario: Invalid gamma
- **WHEN** a session is started with `gamma = 0` or `gamma = 1.5`
- **THEN** the session is rejected with an error stating the valid range

### Requirement: De-duplication
Candidates with identical resolved configs SHALL be merged into one. The merged candidate SHALL keep the highest effective score among them.

#### Scenario: Same config in two runs
- **WHEN** one config has effective score 0.9 in one parent session and 0.64 in another
- **THEN** it appears once among the candidates, with effective score 0.9

### Requirement: Top-n cut after filtering
The system SHALL drop candidates that the search-space check rejects before the top-`n` cut. It SHALL then select the `n` candidates with the highest effective scores. Ties SHALL be broken by the younger parent session first, then by the better within-run rank. When fewer than `n` candidates remain, all remaining candidates SHALL be selected and the shortfall SHALL be recorded.

#### Scenario: Filtering before the cut
- **WHEN** `n = 5`, and 2 of the 6 highest-scoring candidates fall outside the current search space
- **THEN** the 5 selected seeds are the 5 highest-scoring candidates that fall inside the space

#### Scenario: Fewer candidates than n
- **WHEN** `n = 10` and only 6 candidates remain after filtering
- **THEN** all 6 are selected, and the session records that 4 seed slots went unfilled

### Requirement: Seed provenance recorded
For each selected seed, the system SHALL record which parent session and trial it came from, its within-run percentile and its effective score.

#### Scenario: Provenance visible
- **WHEN** a warm session selects a seed from a parent session's trial
- **THEN** the trial that runs that seed records the parent session ID, the source trial, the percentile and the effective score
