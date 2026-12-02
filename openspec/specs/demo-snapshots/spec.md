# demo-snapshots Specification

## Purpose

Provides a runnable demo that simulates monthly full data snapshots from the public Bike Sharing (hourly) dataset and walks through fresh, warm and greedy sessions and their promotion outcomes.

## Requirements

### Requirement: Monthly snapshot simulation
The demo SHALL build snapshot `k` from the Bike Sharing hourly dataset as every row from the dataset's first `k` calendar months. Each snapshot SHALL be returned as a full table, which the demo script splits and passes to the search estimator as a user would. The target SHALL be the hourly rental count.

#### Scenario: Snapshot contents
- **WHEN** the demo builds snapshot 7
- **THEN** it contains every row from the dataset's first 7 calendar months and no later rows

#### Scenario: Snapshot past the end of the data
- **WHEN** a snapshot number greater than the number of months in the dataset is requested
- **THEN** the demo fails with an error stating the largest valid snapshot number

### Requirement: Dataset cached after the first download
The demo SHALL download the dataset on first use and SHALL use a local copy on later runs, without network access.

#### Scenario: Offline rerun
- **WHEN** the demo has run once and is run again with no network
- **THEN** it loads the dataset from the local copy and runs normally

### Requirement: Demo split and metric
By default the demo SHALL use the temporal split helper for a one-month test window (the snapshot's last month), and a predefined single validation split on the month before, with negated RMSE as the scorer.

#### Scenario: Split of snapshot 6
- **WHEN** the demo splits snapshot 6
- **THEN** month 6 is the test set, month 5 the validation set, and months 1 to 4 the training set

### Requirement: Demo walkthrough script
The demo script SHALL run these sessions in order through the search estimator, fitting and then promoting each, against one fresh tracking store and registry, each using the parent sessions created earlier in the same run:

1. a fresh session on snapshot 6
2. a warm session on snapshot 7, seeded from session 1
3. a greedy session on snapshot 8, seeded from session 2
4. a warm session on snapshot 9, seeded from sessions 2 and 3 with `gamma = 0.8`

#### Scenario: Full walkthrough
- **WHEN** the demo script is run end to end
- **THEN** four sessions are recorded in the order above, session 1 records a first promotion, and each later session records a promotion decision

### Requirement: Walkthrough summary
After each session the demo script SHALL print the search estimator's session summary: the mode requested and run, the data version, the best validation score, the refit test scores, and the promotion decision.

#### Scenario: Summary after a greedy session
- **WHEN** the greedy session on snapshot 8 finishes
- **THEN** the script prints its mode, data version, best validation RMSE, the champion's and challenger's test RMSE, and the decision

### Requirement: Sliding-window preprocessing example
The demo SHALL include a sliding-window function that keeps only the most recent configurable number of months, applied in the demo script before splitting when a user turns it on. It SHALL be off by default.

#### Scenario: Sliding window enabled
- **WHEN** the sliding window is turned on with 6 months and snapshot 9 is loaded
- **THEN** only months 4 to 9 reach the split

### Requirement: Runs on a single machine
The demo SHALL run on a single machine with CPUs only, using a small default trial budget for each session.

#### Scenario: CPU-only machine
- **WHEN** the demo is run on a machine with no GPU
- **THEN** all four sessions complete
