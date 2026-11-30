# data-versioning Specification

## Purpose

Turns each full data snapshot into a train, validation and test split with a content-derived data version, so that scores are only ever compared when they come from the same data.

## Requirements

### Requirement: Snapshot loading
The system SHALL obtain each session's data from a user-supplied snapshot loader that returns the complete tabular dataset for that refresh, including a time column and a target column. A snapshot SHALL be treated as a full replacement of any earlier snapshot, never as an increment.

#### Scenario: Loader returns a full snapshot
- **WHEN** a session starts and the loader returns a table with the configured time and target columns
- **THEN** the system uses that table, and only that table, as the session's data

#### Scenario: Required column missing
- **WHEN** the loader returns a table without the configured time column or target column
- **THEN** the session fails before any trial runs, with an error naming the missing column

### Requirement: Optional preprocessing hook
The system SHALL apply a user-supplied preprocessing hook to the snapshot before splitting, when one is configured. When none is configured, the snapshot SHALL be used unchanged.

#### Scenario: Hook drops old rows
- **WHEN** a hook is configured that removes rows older than a cutoff
- **THEN** the removed rows appear in none of the train, validation or test sets

#### Scenario: No hook configured
- **WHEN** no preprocessing hook is configured
- **THEN** the split is computed from the snapshot exactly as the loader returned it

### Requirement: Temporal split
The system SHALL split the preprocessed snapshot by the time column into a test set (the most recent window), a validation set (the window immediately before it) and a training set (all earlier rows). Window lengths SHALL be configurable.

#### Scenario: Split by time
- **WHEN** a snapshot covers months 1 to 9, with one-month validation and test windows
- **THEN** the test set holds month 9, the validation set holds month 8, and the training set holds months 1 to 7

#### Scenario: Empty split
- **WHEN** the configured windows leave the train, validation or test set with no rows
- **THEN** the session fails before any trial runs, with an error naming the empty set

### Requirement: Content-derived data version
The system SHALL derive a data version from the contents of the train, validation and test sets after preprocessing, together with the split configuration. The same contents and configuration SHALL always produce the same data version.

#### Scenario: Same snapshot, same version
- **WHEN** two sessions load identical snapshots with the same hook and split configuration
- **THEN** both sessions record the same data version

#### Scenario: Restated row changes the version
- **WHEN** a new snapshot differs from an earlier one in a single value of a single row that survives preprocessing
- **THEN** the new session records a different data version

#### Scenario: Split configuration changes the version
- **WHEN** the same snapshot is split with a different validation or test window length
- **THEN** the session records a different data version

### Requirement: Optional data label and feature schema record
The system SHALL accept an optional human-readable data label for each session and record it alongside the data version. The system SHALL also record the feature column names and types of each session's data. A change in feature columns between sessions SHALL be recorded but SHALL NOT block the session.

#### Scenario: Label recorded
- **WHEN** a session is started with the label `2012-03`
- **THEN** the session's record shows both the label `2012-03` and the content-derived data version

#### Scenario: Feature columns change
- **WHEN** a snapshot adds a feature column that earlier snapshots did not have
- **THEN** the session runs normally and its record lists the new feature column set
