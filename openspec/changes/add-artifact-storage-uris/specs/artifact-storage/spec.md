# Spec Delta

## Purpose

Lets each template instance choose where session artifacts and trial results are stored, addressed by URI (local path, object store or network filesystem), so state can be shared across machines and users.

## ADDED Requirements

### Requirement: Configurable artifact location
The system SHALL accept an optional artifact location URI, set in the user config or on the command line. When set, every artifact a session records (trials table, refit models) SHALL be stored under that location. A command-line value SHALL override the user config value.

#### Scenario: Artifacts stored in an object store
- **WHEN** a session runs with artifact location `s3://team-bucket/hpo`
- **THEN** its trials table and its registered champion model are stored under `s3://team-bucket/hpo`, and a later warm session on another machine reads that trials table from there

#### Scenario: Command line overrides config
- **WHEN** the user config sets artifact location `/data/hpo` and the command line sets `s3://team-bucket/hpo`
- **THEN** the session stores its artifacts under `s3://team-bucket/hpo`

### Requirement: Configurable trial results storage
The system SHALL accept an optional trial-results storage URI, set in the user config or on the command line, where the tuning engine writes per-trial results. A command-line value SHALL override the user config value.

#### Scenario: Shared results path
- **WHEN** a session runs with trial-results storage `s3://team-bucket/ray-results`
- **THEN** per-trial results of that session are written under `s3://team-bucket/ray-results`

### Requirement: Defaults preserve local behavior
When no artifact location or trial-results storage is configured, the system SHALL store artifacts and trial results locally, exactly as it did before these settings existed.

#### Scenario: Nothing configured
- **WHEN** a session runs with neither storage setting configured
- **THEN** artifacts are stored at the tracking store's default location and trial results in the local default directory, and no storage error is raised

### Requirement: Storage settings checked before anything is recorded
The system SHALL check each configured storage URI before the session records anything. The session SHALL be rejected, with nothing recorded, if:
- a URI's scheme is not supported;
- the client library for the artifact location's scheme is not installed (the error SHALL name the package to install).

#### Scenario: Unsupported scheme
- **WHEN** a session is started with artifact location `ftp2://host/path`
- **THEN** the session is rejected with an error naming the unsupported scheme, and no parent run is created

#### Scenario: Missing client library
- **WHEN** a session is started with artifact location `s3://bucket/prefix` and the S3 client library is not installed
- **THEN** the session is rejected with an error naming the package to install, and no parent run is created

### Requirement: Credentials stay out of configuration
The system SHALL NOT accept storage credentials in the user config or on the command line, including credentials embedded in a URI's user info or query string. Credentials SHALL come from each backend's standard environment and credential chain. The system SHALL NOT record credentials anywhere.

#### Scenario: Credentials from the environment
- **WHEN** a session uses an `s3://` location and AWS credentials are present only in the environment
- **THEN** the session reads and writes artifacts with those credentials, and no credential value appears in the parent run's parameters or tags

#### Scenario: Credentials embedded in a URI
- **WHEN** a session is started with artifact location `s3://key:secret@bucket/prefix`, or with a URI carrying a query string
- **THEN** the session is rejected with an error stating that credentials must come from the environment, nothing is recorded, and the secret does not appear in the error text

### Requirement: Storage locations recorded
The parent run of every session SHALL record the resolved artifact location and the resolved trial-results storage location, including the defaults when nothing was configured.

#### Scenario: Locations visible on the parent run
- **WHEN** a session runs with artifact location `s3://team-bucket/hpo` and default trial-results storage
- **THEN** its parent run records `s3://team-bucket/hpo` as the artifact location and the local default directory as the trial-results storage
