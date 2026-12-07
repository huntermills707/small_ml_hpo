# Spec Delta

## MODIFIED Requirements

### Requirement: Local storage supported
The system SHALL support local storage (plain paths and `file:` URIs, including shared mounts) for both storage parameters without any setup. Local storage and S3-API object storage SHALL be the supported and tested storage; other schemes SHALL be available through registered backends.

#### Scenario: Local storage without setup
- **WHEN** a search is fitted with artifact location `file:///data/hpo` and trial-results storage `/data/ray-results`, and no backend has been registered
- **THEN** fitting proceeds and no storage error is raised

### Requirement: Extensible storage backends
Any URI scheme other than local storage and the built-in S3-API storage SHALL be accepted only after a storage backend for that scheme has been registered. A registration SHALL declare the scheme, the client package the scheme needs (if any), and whether it may be used as the artifact location, the trial-results storage, or both. Registering a backend SHALL NOT require changing the system's code. A registration SHALL only make `fit` accept and check the scheme.

#### Scenario: Registered backend accepted
- **WHEN** a backend for scheme `example` is registered naming an installed client module, and the storage check runs for artifact location `example://bucket/hpo`
- **THEN** the check passes, and a new experiment would be created with artifact location `example://bucket/hpo` unchanged (verified with a stubbed experiment creation; no remote backend is contacted)

#### Scenario: Backend restricted to one parameter
- **WHEN** a backend is registered for the artifact location only, and a search uses that scheme as its trial-results storage
- **THEN** fitting fails with an error naming the scheme and the trial-results storage parameter, and nothing is recorded

## ADDED Requirements

### Requirement: S3-API object storage built in
The system SHALL accept `s3://` URIs for both storage parameters without the user registering a backend, using only the standard S3 API through the standard AWS client configuration, so services other than AWS can be used. Using `s3://` as the artifact location SHALL require the S3 client package and fail before anything is recorded when it is missing; using it only as the trial-results storage SHALL NOT.

#### Scenario: S3-API trial storage without registration
- **WHEN** a search is fitted with trial-results storage `s3://ray-results/hpo`, no backend has been registered, and an S3-API service is reachable through the environment
- **THEN** fitting proceeds, and its per-trial results are written under `s3://ray-results/hpo`

#### Scenario: S3-API artifact location without the client package
- **WHEN** a search with artifact location `s3://mlflow/hpo` is fitted and the S3 client package is not installed
- **THEN** fitting fails with an error naming the package (and the optional install extra that provides it), and no experiment or parent run is created

#### Scenario: User registration replaces the built-in
- **WHEN** a user registers their own backend for scheme `s3`
- **THEN** that registration is used for `s3://` URIs instead of the built-in one

### Requirement: Object store endpoint from the environment
The S3-API endpoint (for a service other than AWS) SHALL be taken only from the standard AWS environment and configuration (for example `AWS_ENDPOINT_URL`), together with the credentials, and SHALL NOT be a search parameter or part of a storage URI. The same storage URI SHALL therefore address the same bucket and prefix on any S3-API service.

#### Scenario: Non-AWS service
- **WHEN** `AWS_ENDPOINT_URL` points at a local S3-API service holding bucket `ray-results`, and a search is fitted with trial-results storage `s3://ray-results/hpo`
- **THEN** per-trial results are written to that service, and the recorded trial-results storage is `s3://ray-results/hpo`, without the endpoint or any credential

#### Scenario: Endpoint in the URI rejected
- **WHEN** a search is fitted with trial-results storage `s3://ray-results/hpo?endpoint_override=objectstore:8333`
- **THEN** fitting fails before anything is recorded, with the same error as any other URI carrying a query string, stating that credentials must come from the environment

### Requirement: Trial storage from RAY_STORAGE without deprecation
When no trial-results storage parameter is set and `RAY_STORAGE` is set, the search SHALL use `RAY_STORAGE` as its trial-results storage, checked and recorded like the parameter, without relying on the tuning engine's deprecated handling of that variable.

#### Scenario: RAY_STORAGE supplies an s3 location
- **WHEN** `RAY_STORAGE` is `s3://ray-results/hpo`, no trial-results storage parameter is set, and a search is fitted
- **THEN** per-trial results are written under `s3://ray-results/hpo`, the parent run records that location, and no deprecation warning about `RAY_STORAGE` is emitted
