# Spec Delta

## MODIFIED Requirements

### Requirement: Snapshot loading
The system SHALL obtain each session's data from a user-supplied snapshot loader that returns the complete tabular dataset for that refresh, including a target column, and including a time column whenever a temporal holdout or temporal validation strategy is configured. A snapshot SHALL be treated as a full replacement of any earlier snapshot, never as an increment.

#### Scenario: Loader returns a full snapshot
- **WHEN** a session starts and the loader returns a table with the configured time and target columns
- **THEN** the system uses that table, and only that table, as the session's data

#### Scenario: Required column missing
- **WHEN** the loader returns a table without the configured time column or target column
- **THEN** the session fails before any trial runs, with an error naming the missing column

#### Scenario: No time column needed
- **WHEN** the holdout is a group holdout, the validation strategy is non-temporal cross-validation, and no time column is configured
- **THEN** the session runs without requiring a time column

#### Scenario: Temporal strategy without a time column
- **WHEN** a temporal holdout or temporal validation strategy is configured and no time column is configured
- **THEN** the session is rejected before any trial runs, with an error stating that the strategy needs a time column

### Requirement: Temporal split
The system SHALL support a temporal holdout that splits the preprocessed snapshot by the time column into a test set (the most recent window), a validation set (the window immediately before it) and a training set (all earlier rows). Window lengths SHALL be configurable. When no holdout is declared, the temporal holdout from the split configuration SHALL be used.

#### Scenario: Split by time
- **WHEN** a snapshot covers months 1 to 9, with one-month validation and test windows
- **THEN** the test set holds month 9, the validation set holds month 8, and the training set holds months 1 to 7

#### Scenario: Empty split
- **WHEN** the configured windows leave the train, validation or test set with no rows
- **THEN** the session fails before any trial runs, with an error naming the empty set

### Requirement: Content-derived data version
The system SHALL derive a data version from the contents of the test set and of every training and validation partition after preprocessing, together with the holdout and validation configuration. The same contents and configuration SHALL always produce the same data version. With the legacy temporal split configuration, the data version SHALL be identical to the version produced before configurable strategies existed.

#### Scenario: Same snapshot, same version
- **WHEN** two sessions load identical snapshots with the same hook and split configuration
- **THEN** both sessions record the same data version

#### Scenario: Restated row changes the version
- **WHEN** a new snapshot differs from an earlier one in a single value of a single row that survives preprocessing
- **THEN** the new session records a different data version

#### Scenario: Split configuration changes the version
- **WHEN** the same snapshot is split with a different validation or test window length
- **THEN** the session records a different data version

#### Scenario: Strategy configuration changes the version
- **WHEN** the same snapshot is used with a different holdout group set, holdout fraction, or validation split or CV object parameters
- **THEN** the session records a different data version

#### Scenario: Legacy configuration keeps its version
- **WHEN** a session uses `SplitConfig(val_window=1, test_window=1)` on a snapshot that an earlier release versioned
- **THEN** the session records the same data version as the earlier release

## ADDED Requirements

### Requirement: Declared group holdout
The system SHALL support a holdout declared as a column and a set of values. Rows whose value in that column is in the set SHALL form the test set. The set SHALL be settable in the user config and overridable on the command line. A declared value absent from the snapshot SHALL fail the session before any trial runs, naming the value.

#### Scenario: New site held out
- **WHEN** the holdout is declared as column `site` with values `{site_17}`
- **THEN** every row with `site = site_17` is in the test set, and no such row is used by any trial

#### Scenario: Declared value missing
- **WHEN** the holdout declares `site_99` and no row has that site
- **THEN** the session fails before any trial runs, with an error naming `site_99`

### Requirement: Custom holdout
The system SHALL support a holdout given as a user function that receives the preprocessed snapshot and returns one true/false value per row. Rows marked true SHALL form the test set.

#### Scenario: Function selects new rows
- **WHEN** the holdout function marks rows whose `batch_id` is greater than 40
- **THEN** exactly those rows form the test set

#### Scenario: Function returns the wrong shape
- **WHEN** the holdout function returns a mask whose length differs from the snapshot's row count, or a non-boolean mask
- **THEN** the session fails before any trial runs, with an error describing the mismatch

### Requirement: Partial holdout of new data
Any holdout SHALL accept an optional fraction in (0, 1]. When set, only that fraction of the declared new rows SHALL form the test set; the remainder SHALL join the non-test rows. The selection SHALL depend only on row contents and the fraction, not on loader row order or the session seed.

#### Scenario: Half of the new site reserved
- **WHEN** the holdout is site `site_17` with fraction 0.5, and `site_17` has 1000 rows
- **THEN** about 500 of those rows form the test set, the rest are available to training and validation, and repeating the session on the same snapshot selects the same rows

#### Scenario: Invalid fraction
- **WHEN** a holdout fraction of 0 or 1.5 is configured
- **THEN** the session is rejected before any trial runs, with an error stating the valid range

### Requirement: Holdout columns excluded from features
A column used to declare a group holdout or to group cross-validation folds SHALL NOT be used as a model feature, unless the user config explicitly marks it as a feature. The time column SHALL never be a feature.

#### Scenario: Site not a feature
- **WHEN** the holdout is declared on column `site` and the user config does not mark `site` as a feature
- **THEN** no trial or refit model uses `site` as an input, and the recorded feature schema shows it as excluded

### Requirement: Holdout recorded
The parent run SHALL record a description of the holdout: its kind, its column, its declared values or function name, its fraction, and the test set's row count.

#### Scenario: Group holdout visible
- **WHEN** a session holds out site `site_17` with fraction 0.5
- **THEN** its parent run records the holdout kind `group`, the column `site`, the value `site_17`, the fraction 0.5, and the test row count
