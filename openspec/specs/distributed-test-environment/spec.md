# distributed-test-environment Specification

## Purpose

Provides a local, single-machine stand-in for a real distributed deployment (a Kubernetes cluster running Ray, an S3-API object store and an MLflow tracking server), so the template can be shown to run when its cluster, storage and tracking are separate external systems.

## Requirements

### Requirement: Platforms are external targets
The library SHALL contain no code specific to Kubernetes, a particular object store product or a particular tracking server deployment. The cluster, object store and tracking server SHALL be reached only through the search parameters and environment variables the library already honors, and the environment SHALL live entirely outside the library.

#### Scenario: Library unchanged by the environment
- **WHEN** the distributed test environment is added to the repository
- **THEN** no library module references Kubernetes, KubeRay, the object store product or the environment's files, and the installed package does not include them

### Requirement: Targets described by environment profiles
Each target SHALL be described by a profile: a set of environment variables (tracking URI, trial-results storage, and the object store's endpoint and credential variables). Every setting the walkthrough needs to run on a target SHALL come from its profile, so switching targets requires no code change. Profiles with real credentials SHALL NOT be committed, and the environment's tooling SHALL NOT print credential values.

#### Scenario: Everything from the profile
- **WHEN** the walkthrough runs on the local environment
- **THEN** its tracking URI, trial-results storage, object store endpoint and credentials all come from the environment's profile, and none of them appear in the library or demo code

#### Scenario: Credentials not printed
- **WHEN** the environment is brought up
- **THEN** its output names the profile files to use and does not contain any credential value

### Requirement: Local environment lifecycle
The repository SHALL provide one command that brings up the environment on a single machine with a container runtime: a local Kubernetes cluster with a Ray operator, an S3-API object store with the buckets the profile names, and an MLflow tracking server whose metadata is in a database and whose artifacts are served from the object store. Bringing it up again SHALL be safe, and one command SHALL tear it down entirely. Its endpoints SHALL be reachable from the host only on the loopback interface.

#### Scenario: Bring up from nothing
- **WHEN** the bring-up command is run on a machine with a container runtime and the required command-line tools, and no environment exists
- **THEN** the Kubernetes cluster, Ray operator, object store with its buckets and tracking server are all ready, and the tracking server and object store answer on loopback host ports

#### Scenario: Repeated bring-up
- **WHEN** the bring-up command is run while the environment already exists
- **THEN** it completes without error and leaves one environment

#### Scenario: Teardown
- **WHEN** the teardown command is run
- **THEN** the Kubernetes cluster and everything in it are removed, and no containers of the environment remain

### Requirement: One image for driver and workers
The environment SHALL run the driver and every Ray node from one image built from the repository's locked dependencies, with the demo dataset included, so every node uses the same Python, Ray and library versions and no pod needs internet access.

#### Scenario: Same image everywhere
- **WHEN** a session runs on the environment
- **THEN** the head and every worker pod of its Ray cluster run the same image digest, and the session completes without any pod downloading data

### Requirement: Sessions run as cluster jobs
Each session SHALL run as a job submitted to the environment's Ray cluster, with the driver running inside the cluster rather than connecting from outside through a remote client. Each job SHALL run on its own Ray cluster, so sessions share state only through the external tracking server and object store.

#### Scenario: Walkthrough as separate jobs
- **WHEN** the walkthrough's four sessions are submitted as four jobs in order
- **THEN** each job reports a different Ray cluster, each later session finds its parent sessions and the current champion through the tracking server, and all four record their promotion decisions

### Requirement: Distributed execution verified
The environment's tests SHALL verify that a session runs trials on more than one Ray worker node, that its trial results land in the object store, that its artifacts are stored through the tracking server, and that no shared-storage warning is raised.

#### Scenario: Trials across worker pods
- **WHEN** a session with two concurrent trials that each reserve a whole worker's CPUs is run on the environment with two worker nodes
- **THEN** its child runs record two distinct node IDs, the trial-results bucket contains that session's per-trial results, its trials table is retrievable through the tracking server, and its parent run records no shared-storage warning

### Requirement: Concurrent promotions verified across independent drivers
The environment's tests SHALL make two jobs, on separate Ray clusters with separate local filesystems, start promoting the same registered model at the same time, and SHALL verify that the conflict is detected.

#### Scenario: Two jobs promote one model at once
- **WHEN** two fitted sessions naming the same registered model wait until both are ready and then promote at the same time from two jobs
- **THEN** exactly one promotion completes and moves the champion, the other fails with the concurrent-promotion error, its registered version is marked as not promoted, and the champion's recorded baseline is the champion that preceded it

### Requirement: Environment tests opt-in
Tests that need the environment SHALL be marked so they can be selected separately, and SHALL be skipped, not failed, when the environment is not reachable. The default test run and the default CI SHALL be unaffected by their presence.

#### Scenario: No environment available
- **WHEN** the full test suite is run on a machine where the environment is not running
- **THEN** the environment tests are reported as skipped and every other test runs as before
