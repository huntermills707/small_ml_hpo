# Spec Delta

## MODIFIED Requirements

### Requirement: Demo walkthrough script
The demo script SHALL run these sessions in order through the search estimator, fitting and then promoting each, against the walkthrough run's own tracking state, each using parent sessions of the same walkthrough run:

1. a fresh session on snapshot 6
2. a warm session on snapshot 7, seeded from session 1
3. a greedy session on snapshot 8, seeded from session 2
4. a warm session on snapshot 9, seeded from sessions 2 and 3 with `gamma = 0.8`

#### Scenario: Full walkthrough
- **WHEN** the demo script is run end to end
- **THEN** four sessions are recorded in the order above, session 1 records a first promotion, and each later session records a promotion decision

## ADDED Requirements

### Requirement: Walkthrough targets from the environment
The demo script SHALL take its tracking store, trial-results storage and cluster from the environment variables the search already honors. With none of them set, it SHALL behave as before: a fresh local tracking store and a new local Ray instance.

#### Scenario: Nothing set
- **WHEN** the demo script is run with no tracking, storage or cluster environment variables set
- **THEN** it creates a fresh local tracking store, runs on a new local Ray instance, and prints how to inspect the local store

#### Scenario: External targets
- **WHEN** the demo script is run with the tracking URI set to an MLflow server, the trial-results storage set to an `s3://` location and a cluster address set
- **THEN** every session is recorded on that server, writes trial results to that location and runs its trials on that cluster

### Requirement: Walkthrough trial settings
The demo script SHALL let the user set, per invocation, the trial budget, the maximum concurrent trials and the CPUs each trial reserves. Unset values SHALL keep the current defaults.

#### Scenario: Whole-worker trials
- **WHEN** the demo script is run with two concurrent trials of two CPUs each
- **THEN** each session's parent run records a concurrency of 2 and 2 CPUs per trial

### Requirement: Walkthrough run namespaces
Against an external tracking store, the demo script SHALL NOT delete existing data. Each walkthrough run SHALL use its own namespace, given or generated, which names its experiment and registered model, so runs sharing a store do not see each other's sessions or champions. A namespace SHALL contain only characters valid in both names, and an invalid one SHALL be rejected before anything is recorded.

#### Scenario: Two walkthroughs on one server
- **WHEN** two walkthrough runs with different namespaces use the same MLflow server
- **THEN** each run's sessions find only their own parents and champion, and neither run's data is deleted

#### Scenario: Invalid namespace
- **WHEN** the demo script is given a namespace containing `:` or `/`
- **THEN** it fails before anything is recorded, with an error naming the allowed characters

### Requirement: One session per invocation
The demo script SHALL be able to run a single walkthrough session per invocation, given the session number and namespace, finding that session's parents in the tracking store. Each parent SHALL resolve to exactly one finished session of that namespace. Running the four sessions as separate invocations SHALL record the same modes, parent links and one promotion decision per session as one end-to-end run.

#### Scenario: Sessions as separate invocations
- **WHEN** sessions 1 to 4 of one namespace are run as four separate invocations, in order, in different processes
- **THEN** each session records the mode the walkthrough defines, links to the parent sessions it defines, and records one promotion decision

#### Scenario: Missing parent session
- **WHEN** session 3 of a namespace is run before session 2 of that namespace exists
- **THEN** the invocation fails before fitting, with an error naming the missing session

#### Scenario: Duplicate parent session
- **WHEN** session 2 of a namespace has been run twice, and session 3 of that namespace is then run
- **THEN** the invocation fails before fitting, with an error naming the duplicated session
