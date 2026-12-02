# Spec Delta

## Purpose

Lets each search choose where session artifacts and trial results are stored, addressed by URI (local path, object store or network filesystem), so state can be shared across machines and users.

## ADDED Requirements

### Requirement: Configurable artifact location
The search estimator SHALL accept an optional artifact location URI as a constructor parameter. When set, every artifact the session records (the trials table, and the models logged by promotion) SHALL be stored under that location. Like other parameters, it SHALL be stored as given at construction, preserved by cloning, and validated when `fit` is called.

#### Scenario: Artifacts stored in an object store
- **WHEN** a search fitted with artifact location `s3://team-bucket/hpo` is then promoted
- **THEN** its trials table and its registered champion model are stored under `s3://team-bucket/hpo`, and a later warm search on another machine, sharing the tracking store and naming this session as a parent, reads that trials table from there

#### Scenario: Cloning keeps the location
- **WHEN** a search constructed with artifact location `s3://team-bucket/hpo` is cloned
- **THEN** the clone's parameters include the same artifact location

### Requirement: Artifact location of an existing experiment
An experiment's artifact location SHALL be fixed when the experiment is created. When `fit` uses an experiment that already exists and an artifact location is set, the location SHALL match the experiment's, or `fit` SHALL be rejected before anything is recorded, with an error naming both locations and suggesting a new experiment name. When no artifact location is set, an existing experiment SHALL be used with its own location.

#### Scenario: Matching location
- **WHEN** two searches with the same experiment name and artifact location `/data/hpo` are fitted one after the other
- **THEN** both sessions store their artifacts under `/data/hpo`

#### Scenario: Different location for an existing experiment
- **WHEN** an experiment was created with artifact location `/data/hpo`, and a search with the same experiment name and artifact location `s3://team-bucket/hpo` is fitted
- **THEN** fitting fails with an error naming both locations and suggesting a new experiment name, and no parent run is created

### Requirement: Configurable trial results storage
The search estimator SHALL accept an optional trial-results storage URI as a constructor parameter, where the tuning engine writes per-trial results.

#### Scenario: Shared results path
- **WHEN** a search is fitted with trial-results storage `s3://team-bucket/ray-results`
- **THEN** per-trial results of that session are written under `s3://team-bucket/ray-results`

### Requirement: Defaults preserve local behavior
When neither storage parameter is set, the system SHALL store artifacts and trial results locally, exactly as it did before these parameters existed.

#### Scenario: Nothing configured
- **WHEN** a search is fitted with neither storage parameter set
- **THEN** artifacts are stored at the tracking store's default location and trial results in the local default directory, and no storage error is raised

### Requirement: Storage settings checked before anything is recorded
The system SHALL check each storage URI when `fit` is called, before the session records anything, and not at construction. `fit` SHALL be rejected, with nothing recorded, if:
- a URI's scheme is not supported;
- the client library for the artifact location's scheme is not installed (the error SHALL name the package to install).

#### Scenario: Unsupported scheme
- **WHEN** a search with artifact location `ftp2://host/path` is fitted
- **THEN** fitting fails with an error naming the unsupported scheme, and no experiment or parent run is created

#### Scenario: Missing client library
- **WHEN** a search with artifact location `s3://bucket/prefix` is fitted and the S3 client library is not installed
- **THEN** fitting fails with an error naming the package to install, and no experiment or parent run is created

#### Scenario: Construction does not check
- **WHEN** a search is constructed with artifact location `ftp2://host/path`
- **THEN** construction succeeds, and the error is raised only when `fit` is called

### Requirement: Credentials stay out of configuration
The system SHALL NOT accept storage credentials as search parameters, including credentials embedded in a URI's user info or query string. Credentials SHALL come from each backend's standard environment and credential chain. The system SHALL NOT record credentials anywhere.

#### Scenario: Credentials from the environment
- **WHEN** a search uses an `s3://` location and AWS credentials are present only in the environment
- **THEN** the session reads and writes artifacts with those credentials, and no credential value appears in the parent run's parameters or tags

#### Scenario: Credentials embedded in a URI
- **WHEN** a search with artifact location `s3://key:secret@bucket/prefix`, or with a URI carrying a query string, is fitted
- **THEN** fitting fails with an error stating that credentials must come from the environment, nothing is recorded, and the secret does not appear in the error text

### Requirement: Storage locations recorded
The parent run of every session SHALL record the resolved artifact location and the resolved trial-results storage location, including the defaults when nothing was set.

#### Scenario: Locations visible on the parent run
- **WHEN** a search is fitted with artifact location `s3://team-bucket/hpo` and default trial-results storage
- **THEN** its parent run records `s3://team-bucket/hpo` as the artifact location and the local default directory as the trial-results storage
