# Proposal

## Why

The cluster, storage and tracking parameters (#4, #5) were designed so a session can run on shared, multi-machine infrastructure, but they have only been tested on one machine with local storage, and an in-process simulated Ray cluster whose nodes share one filesystem, IP and Python environment. Nothing yet shows the template working when the cluster, the object store and the tracking server are separate, external systems. Some gaps only appear there:
- two independent drivers promoting the same model can overwrite each other silently;
- two sessions starting on a new experiment at the same time crash on its creation.

This change proves the template on a realistic stand-in: Kubernetes (KubeRay, Kubeflow's Ray integration) plus an S3-API object store and an MLflow tracking server, all running locally. Every platform remains an external target, configured only through environment variables and URIs. Moving to bare-metal Ray, AWS S3 or another S3-API store is therefore a configuration change, never a code change.

## What Changes

- **S3-API object storage becomes a supported, tested backend.**
  - `s3://` works out of the box for trial-results storage and the artifact location.
  - The endpoint and credentials come only from the standard AWS environment and credential chain (e.g. `AWS_ENDPOINT_URL`), never from search parameters.
  - Local storage stays supported without any setup.
  - `RAY_STORAGE` keeps supplying the trial-results storage, but is resolved by the search itself, avoiding Ray's deprecated path.
- **Concurrent promotions are detected, not prevented.**
  - Serializing promotions of one registered model across independent drivers is the user's responsibility, through whatever schedules the sessions (e.g. a Kubernetes CronJob `concurrencyPolicy: Forbid`, Databricks `max_concurrent_runs`, Airflow `max_active_runs`). Promotions from processes sharing one local temp directory stay serialized as today.
  - Before recording its decision and moving the champion alias, promotion re-reads the champion. If another session changed it after this one's comparison started, promotion fails with a clear error, leaves the alias and the session's decision record untouched, and marks the version it registered as not promoted. Instead of silently replacing a newer champion, the losing session must be re-fitted, consistent with the existing "stale promotion attempt" behavior.
  - Every registered version now records which champion version it was compared against, so the champion history can be audited.
- **Concurrent sessions can share a new experiment.** Two sessions that create the same experiment at the same time both proceed on it.
- **A local distributed test environment, outside the library.**
  - Scripts and manifests bring up a kind (Kubernetes-in-Docker) cluster with the KubeRay operator, an S3-API object store server and an MLflow tracking server (Postgres metadata, artifacts served from the object store), plus one image built from `uv.lock`.
  - Tests marked `k8s` run the walkthrough on it as separate Ray jobs, and force two jobs to promote the same model at once. They are skipped when the environment is not available.
  - The library gains no Kubernetes-, object-store- or MLflow-server-specific code. MinIO's images are no longer published, so the environment uses a maintained S3-API server behind product-neutral names. Swapping it is one manifest and profile change.
- **The walkthrough can target external platforms.**
  - It reads its tracking store, trial storage and cluster from the environment, and exposes trial concurrency and per-trial CPUs.
  - It can run one session per invocation, finding parent sessions in the shared tracking store instead of in memory.
  - With an external tracking store, it isolates each walkthrough run under its own namespace instead of deleting the store.
  - Run with no environment set, it behaves as today.

## Capabilities

### New Capabilities
- `distributed-test-environment`: the local stand-in for a real distributed deployment (Kubernetes with KubeRay, an S3-API object store, an MLflow tracking server). It covers how it is brought up and torn down, how platform targets are described as environment-only profiles, the rule that no platform-specific code enters the library, and the end-to-end and concurrency tests that run on it.

### Modified Capabilities
- `artifact-storage`: S3-API storage (`s3://`) becomes built in and tested for both storage parameters, alongside local storage, with its endpoint and credentials from the standard AWS environment. This replaces "local storage is the only supported and tested storage" and narrows "other schemes need registration".
- `model-promotion`: adds the promotion concurrency contract: processes sharing a local temp directory are serialized, serialization between independent drivers is the scheduler's job, and a concurrent champion change is detected before anything is recorded or the alias moves, failing loudly. Versions also record the champion they were compared against.
- `experiment-tracking`: sessions concurrently creating the same new experiment both use it instead of one failing.
- `demo-snapshots`: the walkthrough takes its targets from the environment, can run one session per invocation with parents resolved from the tracking store, and isolates runs against a shared store by namespace.

## Impact

- **Code:**
  - `src/hpo_template/storage.py`: built-in S3 registration.
  - `src/hpo_template/search.py`: resolve `RAY_STORAGE`.
  - `src/hpo_template/promotion.py`: baseline-version record, champion re-check, conflict marking.
  - `src/hpo_template/tracking.py`: tolerate concurrent experiment creation.
  - `demo/run_demo.py` and `demo/demo_config.py`: environment targets, flags, single-session steps, namespaces.
- **New, outside `src/`:**
  - `deploy/`: kind config, KubeRay, object store and MLflow manifests, images, profiles, up/down scripts.
  - `tests/k8s/`: the `k8s`-marked tests and their job entrypoint.
- **Dependencies:** `boto3` as an optional extra (`hpo-template[s3]`), needed only when an `s3://` artifact location is used directly. Ray reaches S3 through pyarrow, already a Ray dependency. The local tooling (Docker, kind, kubectl, helm) is needed only for the `k8s` tests.
- **CI:** the default CI is unchanged, since `k8s` tests are skipped there. An optional, manually triggered workflow can run them on a kind cluster.
- **Docs:** README sections on external targets and profiles, S3-API storage, and promotion scheduling with example scheduler settings. Docstrings are updated where they still say local storage is the only built-in.
