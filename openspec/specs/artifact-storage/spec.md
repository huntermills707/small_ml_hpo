# artifact-storage Specification

## Purpose

Lets each search choose where session artifacts and trial results are stored, addressed by URI (a local or shared path, or a registered remote backend such as an object store), so state can be shared across machines and users.

## Requirements

### Requirement: Configurable artifact location
The search estimator SHALL accept an optional artifact location URI as a constructor parameter. When set, every artifact the session records (the trials table, and the models logged by promotion) SHALL be stored under that location. Like other parameters, it SHALL be stored as given at construction, preserved by cloning, and validated when `fit` is called.

#### Scenario: Artifacts stored on shared storage
- **WHEN** a search fitted with artifact location `/shared/hpo` (a path mounted on every machine) is then promoted
- **THEN** its trials table and its registered champion model are stored under `/shared/hpo`, and a later warm search on another machine, sharing the tracking store and naming this session as a parent, reads that trials table from there

#### Scenario: Cloning keeps the location
- **WHEN** a search constructed with artifact location `/shared/hpo` is cloned
- **THEN** the clone's parameters include the same artifact location

### Requirement: Artifact location of an existing experiment
An experiment's artifact location SHALL be fixed when the experiment is created. When `fit` uses an experiment that already exists and an artifact location is set, the location SHALL match the experiment's, or `fit` SHALL be rejected before anything is recorded, with an error naming both locations and suggesting a new experiment name. When no artifact location is set, an existing experiment SHALL be used with its own location.

#### Scenario: Matching location
- **WHEN** two searches with the same experiment name and artifact location `/data/hpo` are fitted one after the other
- **THEN** both sessions store their artifacts under `/data/hpo`

#### Scenario: Different location for an existing experiment
- **WHEN** an experiment was created with artifact location `/data/hpo`, and a search with the same experiment name and artifact location `/other/hpo` is fitted
- **THEN** fitting fails with an error naming both locations and suggesting a new experiment name, and no parent run is created

### Requirement: Configurable trial results storage
The search estimator SHALL accept an optional trial-results storage URI as a constructor parameter, where the tuning engine writes per-trial results.

#### Scenario: Shared results path
- **WHEN** a search is fitted with trial-results storage `/shared/ray-results`
- **THEN** per-trial results of that session are written under `/shared/ray-results`

### Requirement: Defaults preserve existing destinations
When neither storage parameter is set, the system SHALL store artifacts and trial results wherever the tracking and tuning engines chose before these parameters existed, unchanged. The only addition SHALL be the recorded storage locations.

#### Scenario: Nothing configured
- **WHEN** a search is fitted with neither storage parameter set
- **THEN** artifacts are stored at the tracking store's default location and trial results in the tuning engine's default directory, as before, and no storage error is raised

### Requirement: Local storage supported
The system SHALL support local storage (plain paths and `file:` URIs, including shared mounts) for both storage parameters without any setup. Local storage SHALL be the only supported and tested storage.

#### Scenario: Local storage without setup
- **WHEN** a search is fitted with artifact location `file:///data/hpo` and trial-results storage `/data/ray-results`, and no backend has been registered
- **THEN** fitting proceeds and no storage error is raised

### Requirement: Extensible storage backends
Any URI scheme other than local storage SHALL be accepted only after a storage backend for that scheme has been registered. A registration SHALL declare the scheme, the client package the scheme needs (if any), and whether it may be used as the artifact location, the trial-results storage, or both. Registering a backend SHALL NOT require changing the system's code. A registration SHALL only make `fit` accept and check the scheme.

#### Scenario: Registered backend accepted
- **WHEN** a backend for scheme `example` is registered naming an installed client module, and the storage check runs for artifact location `example://bucket/hpo`
- **THEN** the check passes, and a new experiment would be created with artifact location `example://bucket/hpo` unchanged (verified with a stubbed experiment creation; no remote backend is contacted)

#### Scenario: Backend restricted to one parameter
- **WHEN** a backend is registered for the artifact location only, and a search uses that scheme as its trial-results storage
- **THEN** fitting fails with an error naming the scheme and the trial-results storage parameter, and nothing is recorded

### Requirement: Storage settings checked before anything is recorded
The system SHALL check each storage URI when `fit` is called, before the session records anything, and not at construction. `fit` SHALL be rejected, with nothing recorded, if:
- a URI's scheme has no registered backend (the error SHALL name the scheme and say how to register a backend);
- the client package of the scheme's registered backend is not installed (the error SHALL name the package to install).

#### Scenario: Unregistered scheme
- **WHEN** a search with artifact location `gs://bucket/path` is fitted and no backend for `gs` is registered
- **THEN** fitting fails with an error naming the scheme and how to register a backend, and no experiment or parent run is created

#### Scenario: Missing client package
- **WHEN** a backend for a scheme is registered naming a client package that is not installed, and a search using that scheme is fitted
- **THEN** fitting fails with an error naming the package to install, and no experiment or parent run is created

#### Scenario: Construction does not check
- **WHEN** a search is constructed with artifact location `ftp2://host/path`
- **THEN** construction succeeds, and the error is raised only when `fit` is called

### Requirement: Credentials stay out of configuration
The system SHALL NOT accept storage credentials as search parameters, including credentials embedded in a URI's user info or query string, for any scheme. The same SHALL apply to `RAY_STORAGE` when it supplies the trial-results storage. Credentials SHALL come from each backend's standard environment and credential chain. The system SHALL NOT record credentials anywhere.

#### Scenario: Credentials embedded in a URI
- **WHEN** a search with artifact location `s3://key:secret@bucket/prefix`, or with a URI carrying a query string, is fitted
- **THEN** fitting fails with an error stating that credentials must come from the environment, nothing is recorded, and the secret does not appear in the error text

#### Scenario: Credentials in RAY_STORAGE
- **WHEN** no trial-results storage is set, `RAY_STORAGE` is a URI carrying user info, and a search is fitted
- **THEN** fitting fails with an error naming `RAY_STORAGE` without echoing it, no experiment or parent run is created, and the secret appears in no log output

### Requirement: Storage locations recorded
The parent run of every session SHALL record the resolved artifact location and the resolved trial-results storage location, including the defaults when nothing was set, as the tracking and tuning engines resolved them. A local artifact location SHALL be recorded as an absolute `file:` URI, and a recorded location SHALL never include user info or a query string.

#### Scenario: Locations visible on the parent run
- **WHEN** a search is fitted with artifact location `/shared/hpo` and default trial-results storage
- **THEN** its parent run records `file:///shared/hpo` as the artifact location and the tuning engine's resolved default directory as the trial-results storage
