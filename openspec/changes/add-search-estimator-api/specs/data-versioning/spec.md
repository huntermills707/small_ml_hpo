# Spec Delta

## MODIFIED Requirements

### Requirement: Temporal split
The system SHALL provide a temporal split helper that divides a table by a time column into the rows of the most recent window and all earlier rows. Window lengths SHALL be configurable as whole time units or calendar offsets. Applied twice, it yields test, validation and training sets. A split that leaves either side empty SHALL fail with an error naming the empty side.

#### Scenario: Split by time
- **WHEN** a snapshot covers months 1 to 9 and the helper is applied with a one-month window, then applied again to the earlier rows with a one-month window
- **THEN** the first split's recent side holds month 9, the second's holds month 8, and the remaining rows hold months 1 to 7

#### Scenario: Empty split
- **WHEN** the configured window leaves either side with no rows
- **THEN** the helper fails with an error naming the empty side

### Requirement: Content-derived data version
The system SHALL record `fit` data as a training dataset input and score/promote test data as a test dataset input. Each dataset's digest SHALL cover the full ordered features, target and groups, including column names and types, and nothing else: the cross-validation and scorer SHALL NOT affect it. Identical data SHALL produce the same version.

#### Scenario: Same snapshot, same version
- **WHEN** two sessions are fitted on identical features and target
- **THEN** both sessions record the same data version

#### Scenario: Cross-validation or scorer does not change the version
- **WHEN** the same data is fitted with a different cross-validation splitter or a different scorer
- **THEN** the session records the same data version, and the splitter and scorer differences appear in the session's own record

#### Scenario: Split configuration changes the version
- **WHEN** the same snapshot is split with a different validation or test window length before `fit`
- **THEN** different rows reach `fit`, and the session records a different data version

#### Scenario: Restated row changes the version
- **WHEN** a new snapshot differs from an earlier one in a single value of a single row passed to `fit`
- **THEN** the new session records a different data version

#### Scenario: Row order changes the version
- **WHEN** the same rows are passed to `fit` in a different order
- **THEN** the session records a different data version, because order can change the folds

#### Scenario: Test data versioned
- **WHEN** a fitted search scores and promotes on a test set
- **THEN** the session's run lists the test set as a test dataset input with its digest, alongside the test scores

#### Scenario: Digest covers every row
- **WHEN** two training sets differ only in a row beyond the first ten thousand
- **THEN** their data versions differ

### Requirement: Optional data label and feature schema record
The system SHALL accept an optional human-readable data label for each session and record it alongside the data version. The system SHALL also record the feature column names and types of the data passed to `fit` when it is a table. A change in feature columns between sessions SHALL be recorded but SHALL NOT block the session.

#### Scenario: Label recorded
- **WHEN** a session is fitted with the data label `2012-03`
- **THEN** the session's record shows both the label `2012-03` and the content-derived data version

#### Scenario: Feature columns change
- **WHEN** a session is fitted on a table with a feature column that earlier sessions did not have
- **THEN** the session runs normally and its record lists the new feature column set

## REMOVED Requirements

### Requirement: Snapshot loading
**Reason**: Users load their data themselves and pass it to `fit`; the template no longer calls a loader.
**Migration**: Call your former loader function directly, then split the result (e.g. with the temporal split helper) and pass the training rows to `fit`.

### Requirement: Optional preprocessing hook
**Reason**: Preprocessing of the snapshot happens in user code before splitting, and model preprocessing belongs in the pipeline.
**Migration**: Apply the former hook to the loaded table before splitting; put feature transforms in the pipeline.
