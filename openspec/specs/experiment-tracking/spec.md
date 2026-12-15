# experiment-tracking Specification

## Purpose

Defines what every tuning session records in the tracking store, so that sessions can be inspected, compared within a data version, and used as sources of seeds for later sessions.

## Requirements

### Requirement: One parent run per session
Every session SHALL create exactly one parent run recording:
- requested/actual modes and any fallback reason
- `n_seeds`, `n_startup_trials`, `n_trials`, `gamma` and pruning
- parent run IDs
- data version and label
- search-space fingerprint and definition
- scorer description and direction (always greater-is-better)
- CV splitter, fold count and a digest of the materialized folds
- estimator identity and common refit seed

#### Scenario: Warm session that fell back
- **WHEN** a warm session is forced to a fresh start
- **THEN** its parent run records the requested mode `warm`, the mode run `fresh`, and the reason for the fallback

### Requirement: Parent run status
A parent run SHALL be marked completed only when `fit` has finished every step, including the refit of the best config when refit is enabled. A `fit` that stops on an error SHALL mark its parent run as failed and record the error. Test scoring and promotion SHALL log to the completed parent run afterwards; an error during them SHALL be recorded on the parent run and raised, without changing its status.

#### Scenario: Error during tuning
- **WHEN** a session's `fit` fails while trials are running
- **THEN** its parent run is marked failed, records the error, and cannot be used as a source of seeds

#### Scenario: Error during test scoring
- **WHEN** `score` fails after a successful `fit`
- **THEN** the parent run stays completed, records the scoring error in `hpo.score_error`, and can still be used as a source of seeds

#### Scenario: Error during promotion
- **WHEN** `promote` fails after a successful `fit`
- **THEN** the parent run stays completed, records the promotion error, and can still be used as a source of seeds

### Requirement: One child run per trial
Every trial SHALL be recorded as a child run nested under its session's parent run. Each child run SHALL record:

- the trial's config
- its validation score: at each step for step-wise trials, or per fold for single-fit trials, and its final value
- for step-wise trials, the training length at which it stopped
- its outcome: completed, pruned or failed
- for seed trials, the seed's provenance

#### Scenario: Pruned trial recorded
- **WHEN** a step-wise trial is pruned after 40 steps
- **THEN** its child run shows outcome "pruned", its score history up to step 40, and its config

#### Scenario: Single-fit trial recorded
- **WHEN** a trial without step-wise training completes on 5 folds
- **THEN** its child run shows its 5 fold scores, their mean as the final value, and outcome "completed"

### Requirement: Trials table on the parent run
When a session's trials finish, the system SHALL attach to its parent run a single trials table with one row per trial. Each row SHALL hold the trial's config, final validation score, training length (for step-wise trials), outcome, data version and seed provenance.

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

- the challenger's and the champion's test scores, when compared, and the test data version
- the margin
- the decision: challenger promoted, champion retained, first promotion, or promoted without baseline
- the registry version that became champion

#### Scenario: Champion retained recorded
- **WHEN** a session's comparison keeps the champion's config
- **THEN** its parent run records both test scores, the decision "champion retained", and the new champion version

### Requirement: Cross-validation and scorer provenance
Each parent run SHALL record a digest of the materialized folds, so that sessions with identical data but different folds are distinguishable. It SHALL record a scorer description that names functions unambiguously, distinguishing anonymous and locally defined functions by their code and captured values. A scorer that cannot be fully described SHALL be recorded as incompletely described and SHALL NOT be a reason to reject the session.

#### Scenario: Unseeded shuffled folds recorded
- **WHEN** two sessions on the same data use a shuffled k-fold splitter without a seed
- **THEN** both record the same splitter and data version but different fold digests

#### Scenario: Two anonymous scorer functions
- **WHEN** two sessions use scorers built from different anonymous functions defined in the same module
- **THEN** their recorded scorer descriptions differ

#### Scenario: Scorer that cannot be fully described
- **WHEN** a custom scorer carries configuration the description cannot represent
- **THEN** the session runs normally and its record marks the scorer description as incomplete

### Requirement: Concurrent sessions share a new experiment
When sessions in different processes start at the same time with the same experiment name and the experiment does not exist yet, each SHALL use the one experiment that ends up created, and none SHALL fail because another created it first. The existing artifact-location check SHALL then apply to that experiment.

#### Scenario: Two first sessions at once
- **WHEN** two sessions with the same new experiment name and no artifact location are fitted at the same time from two processes
- **THEN** both sessions record their parent runs in the same single experiment, and neither fails on the experiment's creation

#### Scenario: Racing creation with a different artifact location
- **WHEN** another process creates the experiment with artifact location `/a` while a session with artifact location `/b` is starting on the same new experiment name
- **THEN** the session fails with the existing error naming both locations, and no parent run is created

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

### Requirement: Step adapter recorded
Every parent run of a session that trains step by step SHALL record the name of the step adapter matched to its final estimator. Sessions that do not train step by step SHALL record no step adapter.

#### Scenario: XGBoost session
- **WHEN** a holdout search with pruning enabled completes with a stepwise pipeline ending in an XGBoost regressor
- **THEN** its parent run records the built-in XGBoost step adapter

#### Scenario: Session without step-wise training
- **WHEN** a cross-validation search completes
- **THEN** its parent run records no step adapter
