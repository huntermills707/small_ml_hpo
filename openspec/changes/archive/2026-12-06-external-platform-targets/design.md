# Design

## Context

See proposal.md (Why) for the motivation. This section covers only the state that shapes the approach. Facts marked *(verified)* were checked against the locked versions (Ray 2.60.1, MLflow 3.18.0, pyarrow 26.0.1) during the spec review.

- **What crosses node boundaries today.**
  - Data reaches the trials through `tune.with_parameters`, i.e. Ray's object store.
  - Every MLflow write comes from the driver: the `MLflowLoggerCallback` runs in the driver process, and refit and promotion are driver-side.
  - Tune's trial directories are also driver-side. The `StorageContext` is built on the driver, and the driver syncs trial directories up to `storage_path` (`ray/tune/execution/experiment_state.py`) *(verified)*.
  - The trainable never checkpoints, so **workers write nothing to external storage**. Only the driver (the head pod in a RayJob) and the MLflow server need object-store credentials.
- **Cluster connection.** `cluster.connect` honors `ray_address` / `RAY_ADDRESS`, rejects `ray://`, and ships `hpo_template` through `runtime_env.py_modules`.
  - Ray's job supervisor sets the entrypoint's `RAY_ADDRESS` to the GCS address *(verified)*.
  - Ray merges `py_modules` with the job's runtime env unless both set the same field *(verified)*.
  - The `trial-resources` spec needs no change.
- **Storage.**
  - `storage.py` has a backend registry with only local storage built in, and rejects user info and query strings.
  - Ray resolves `s3://` through `pyarrow.fs.FileSystem.from_uri`. pyarrow 26.0.1 reads `AWS_ENDPOINT_URL` / `AWS_ENDPOINT_URL_S3` *(verified)*.
  - Ray 2.60's `RunConfig` still reads `RAY_STORAGE`, but emits a `RayDeprecationWarning` *(verified)*. The library currently relies on that path.
- **Promotion** (`promotion.py`, `search.py`):
  - `promote` holds a `FileLock` in the process's temp directory, keyed on the tracking URI string and the model name.
  - `promote_search` reads the champion through `get_champion` (which requires this system's config tag), refits and compares, then registers a version or **resumes** one already tagged with this session.
  - It writes version tags, then logs immutable decision params through an idempotent `log_param_once`, then moves the alias.
  - "The champion changed between attempts" is already a terminal "stale promotion attempt … re-fit" error.
  - No version records the champion it was compared against; the run's `champion_version` param is the *new* version *(verified)*.
- **Experiment creation.** `tracking.ensure_experiment` gets, then creates, with no handling for "already exists", so two sessions starting on a new experiment race *(verified)*.
- **Demo.**
  - `demo/run_demo.py` chains parent IDs in memory and wipes a local SQLite store.
  - `demo_config.make_search` exposes neither `resources_per_trial` nor `max_concurrent_trials`.
  - `demo/data/` is git-ignored *(verified)*.
- **Object store images.** `minio/minio`, `minio/mc`, `quay.io/minio/minio` and `bitnami/minio` are no longer pullable. SeaweedFS, RustFS and Garage images are *(verified)*.
- **This machine:** Docker 29, kind 0.32, 12 CPUs, about 30 GB of RAM.

## Goals / Non-Goals

**Goals:**
- Run the unmodified library on Kubernetes (KubeRay), an S3-API object store and an MLflow server, all local, end to end. This includes cross-job state sharing and a deterministic concurrent-promotion test.
- Keep every platform an external target: profiles of environment variables only.
- Make the promotion race fail loudly instead of corrupting silently, without coordination infrastructure.

**Non-Goals:**
- A full Kubeflow installation. KubeRay is the Ray integration Kubeflow uses.
- A distributed promotion lock or lease, or closing the remaining compare-and-set window (D8).
- Retrying a promotion that lost a race. The session is re-fitted instead (D8).
- Production manifests (ingress, TLS, secrets management, autoscaling), GPUs, resume, time budgets.
- Running the `k8s` tests in the default CI.

## Decisions

### D1. Platforms live outside `src/`
Everything platform-specific lives under `deploy/` and `tests/k8s/`. The library reads only what it already honors: `RAY_ADDRESS`, `MLFLOW_TRACKING_URI`, `RAY_STORAGE`, and the AWS environment through pyarrow and boto3. A default-suite test greps `src/hpo_template` for platform names and `deploy/` paths.
- *Alternative:* `hpo_template.k8s` helpers. Rejected: they couple the library to one platform.

### D2. Profiles: separate in-cluster and host files
The kind environment has two committed profiles with throwaway credentials that exist only inside kind:
- `deploy/profiles/kind.cluster.env`: in-cluster endpoints (`http://mlflow:5000`, `http://objectstore:8333`).
- `deploy/profiles/kind.host.env`: loopback NodePort endpoints, used by the `k8s` tests on the host.

Besides those:
- `deploy/profiles/bare-metal.env.example` holds placeholders. It is the documented swap target. Other targets (AWS S3 and similar) are README examples, not files.
- `up.sh` turns `kind.cluster.env` into a ConfigMap (non-secret values) and a Secret (`AWS_*`). It prints only the profile *paths*.
- `.gitignore` excludes `deploy/profiles/*.env` except the two `kind.*` files.
- *Alternative:* one profile with both endpoints. Rejected: the endpoints differ, and a renderer that picks between them would hide which one is used.

### D3. kind + KubeRay (Helm, pinned), not Kubeflow
- The kind config has one node, and `extraPortMappings` with `listenAddress: 127.0.0.1` for the MLflow and object store NodePorts.
- The KubeRay operator is installed with Helm with chart and app version pinned to a release supporting Ray 2.60.
- The object store, Postgres and MLflow are kustomize manifests (`kubectl apply -k deploy/kind/`). The object store lives in its own overlay (`deploy/kind/objectstore/`) under the service name `objectstore`, so swapping the product touches only that overlay and the endpoint in the profiles.

### D4. Each session is a RayJob with its own RayCluster; no long-lived-cluster mode
- `deploy/kind/submit.py` renders and applies a RayJob per session. It sets:
  - the entrypoint `python -m demo.run_demo --session N --namespace NS [trial flags]`;
  - `shutdownAfterJobFinishes: true` and `ttlSecondsAfterFinished` long enough for the tests to read the job status and logs;
  - the ConfigMap as env on head and workers, and the Secret on the **head only** (D6).
- The head runs with `num-cpus: 0`, so trials land only on two workers with 2 CPUs each.
- The tests identify clusters by the RayJob's `status.rayClusterName`, not by the GCS address recorded on the parent run, which a later head pod can reuse.
- Bare-metal equivalent: `ray job submit --address http://<head>:8265 -- python -m demo.run_demo ...`, the same entrypoint.
- *Alternative:* one long-lived RayCluster. Rejected and cut from scope: every driver would run on the same head pod, so its shared `/tmp` lock would hide the race between independent drivers, and local disk could leak state.
- *Alternative:* a Ray Client driver. Rejected by the existing `trial-resources` spec.

### D5. One image built from `uv.lock`, dataset baked in
`deploy/image/Dockerfile`:
- `python:3.13-slim` plus `libgomp1` (LightGBM links it dynamically) and a pinned `uv`;
- `uv sync --locked --no-dev --extra s3`;
- copies `src/` and `demo/`;
- **downloads the demo dataset during the build** (it is git-ignored), so pods need no internet.

A `.dockerignore` excludes `.venv/`, `demo_runs/`, `mlruns/`, `old/`, `dist/` and caches. The image is loaded with `kind load docker-image`. The smoke check imports `hpo_template`, `ray` and `lightgbm`.
- *Alternative:* the `rayproject/ray` base image. Rejected: its Python and Ray would have to match the lock exactly.

### D6. MLflow server with Postgres metadata and artifacts served from the object store
- The server runs `mlflow server --backend-store-uri postgresql://... --artifacts-destination s3://mlflow --serve-artifacts`. Its image pins `mlflow` to the locked version, plus `psycopg2-binary` and `boto3`.
- Clients use `MLFLOW_TRACKING_URI` only. The experiment's artifact location is `mlflow-artifacts:/...`, which `storage.py` already normalizes.
- Object-store credentials are configured only on the MLflow server and the Ray **head** pods (drivers, which sync trial directories). Worker pods are not started with them, but this is not isolation: Ray Tune (2.60.1, `ray/tune/execution/class_cache.py`) copies the driver's `AWS_*` credential variables into every trial actor's runtime env, so trials on workers receive the head's credentials. Least privilege therefore comes from scoping the driver's key to the sessions' buckets, not from worker startup.
- Served artifacts are chosen for simpler routing (one URL), not for credential isolation, since drivers hold S3 credentials anyway for `RAY_STORAGE`.
- No `MLFLOW_S3_ENDPOINT_URL`: botocore honors `AWS_ENDPOINT_URL`, which keeps the endpoint in the standard AWS variable, as the `artifact-storage` spec requires.

### D7. Object store: SeaweedFS behind a product-neutral service
- MinIO's images are gone. SeaweedFS (`weed server -s3`, single container, Apache-2.0, mature S3 gateway) serves as `objectstore:8333`, with an identities config generated from the profile's keys.
- Buckets are created by a one-shot Job running the **project image** with `boto3` (`create_bucket`, ignoring "already owned"). The bucket step itself therefore uses only the S3 API and works for any S3 server. `up.sh` deletes and re-creates that Job on every run, so bring-up can be repeated.
- *Alternatives:* RustFS (closest to MinIO's UX, but young) and Garage (stable, but needs a layout bootstrap step). Either drops in by replacing the overlay.

### D8. Promotion: the scheduler serializes, the library detects
1. **Baseline record.** `promote_search` keeps the compared champion's version number (`None` for a first promotion or no baseline). It writes it as a `baseline_champion_version` version tag ("none" when absent) together with the other version tags.
2. **Re-check placement.** After the version is registered and tagged, and **before** `log_param_once` and the alias update, it re-reads the alias with a raw `get_model_version_by_alias` call. "Not found" means no champion. It does not use `get_champion`, which would raise on a foreign version without config tags. The order is now: re-check → decision params → alias. A conflict therefore raises before any immutable param is written, and a failure in param logging still leaves the alias untouched (today's behavior, kept).
3. **On mismatch:**
   - record the conflict on the session first (`search._promotion_conflict`, holding the model name, the version and both version numbers), so a failed write below cannot leave a retry free to promote; the replay writes to that model and holds its lock even if `model_name` changed since;
   - write the conflict details (`hpo.promotion_conflict`, both version numbers) to the new version, then add `hpo.promotion_status=conflict`, then set its `decision` tag to `not promoted: concurrent promotion`;
   - tag the parent run `hpo.promotion_conflict` with both version numbers;
   - raise `ConcurrentPromotionError` (a `RuntimeError` naming the model and the advice).
4. **Terminal for the session.** `promote` raises when `_promotion_conflict` is set, consistent with the existing stale-attempt semantics; before raising it repeats the (idempotent) conflict writes, so marking that a failure interrupted is completed and nothing else is written. A session without that state — a copy taken before the conflict — is rejected the same way when one of its registered versions carries `hpo.promotion_status=conflict`, checked before any comparison. Every version is registered with the champion it observed (`hpo.observed_champion_version`, atomic with the registration); a session copy whose pending version observed a different champion than the current one is treated as conflicted even when no conflict write committed. A retry whose observed champion is the session's own pending version (the alias move committed but the call failed) is rejected before any tag write. Terminal handling avoids two problems a retry would have:
   - pending-version resumption would pick up the conflicted version (`promotion.py:391-409`);
   - re-logging the `model/` artifact would overwrite the source of the conflicted version's `runs:/` URI.
5. **The local FileLock stays.** Its scope is processes sharing one temp directory and the same tracking-URI string, and the spec says exactly that.
6. **Remaining window:** there are milliseconds between the re-check and the alias update, now including param logging. MLflow has no compare-and-set on aliases. This is accepted and documented next to the scheduler settings.
- *Alternative:* retry after a conflict, by excluding conflicted versions from resumption and using a per-attempt artifact path. Rejected: it means more state and more paths to test, for a case that only arises when the user's scheduler contract is broken.
- *Alternative:* a lease lock in the MLflow registry. Deferred.

### D9. Experiment creation tolerates a race
`ensure_experiment` catches `RESOURCE_ALREADY_EXISTS` from `create_experiment`, re-fetches by name, and continues into the existing artifact-location comparison. This is needed by the concurrency test (both jobs start a new namespace) and by real overlapping schedules.

### D10. `RAY_STORAGE` resolved by the search
When `storage_path` is unset, `fit` reads `RAY_STORAGE` itself. It already does for the checks and the shared-storage warning. It passes the value as the explicit `storage_path` to `RunConfig`, so Ray's deprecated branch is never used, and the existing credential and record rules apply unchanged.

### D11. Demo: environment targets, trial flags, steps, namespaces
- **Targets:** `run_demo` uses `MLFLOW_TRACKING_URI` when set (no deletion). Otherwise it uses today's fresh local SQLite store.
- **Trial flags:** `--n-trials`, `--max-concurrent-trials`, `--cpus-per-trial` and `--step-budget` are passed through `make_search`. Unset flags keep the current defaults.
- **Namespace:** `--namespace` must match `[A-Za-z0-9_.-]+`; when omitted, it is generated as `YYYYmmddTHHMMSS-<4 hex>` and printed. It names the experiment `bike_sharing_<ns>` and the model `bike_sharing_champion_<ns>`.
- **Steps:** `--session N` runs one session.
  - Parents are tagged `demo.namespace` / `demo.session` through the MLflow client (demo code).
  - Each parent must resolve to exactly one FINISHED run. Zero or several fail before `fit`.
  - With no flags, all four sessions run in one process, as today.

### D12. Testing layers
- **Default suite (deterministic):**
  - The conflict paths are tested by moving the alias with a direct `MlflowClient` call from a monkeypatched point between comparison and re-check, all in the test: conflict, first-promotion race, foreign champion, version marking, the run tag with no decision params, and the terminal second `promote`.
  - The baseline tags across first / challenger / retained promotions.
  - Concurrent `ensure_experiment` (two threads, same SQLite).
  - `RAY_STORAGE` resolution with no warning.
  - S3 at check level only: built-in registration, the client-package error, endpoint-in-URI rejection, and redaction (no fake object store).
  - Demo flags, steps, namespaces and duplicates against local SQLite; the D1 grep test.
  - Same-temp-directory serialization is already covered by `test_overlapping_promotions_are_serialized`. No new test.
- **`k8s` suite** (`tests/k8s/`, skipped unless the kind context exists and the MLflow loopback port answers):
  - the walkthrough as four RayJobs;
  - distributed-execution checks;
  - the concurrency test, made deterministic by a **barrier**. Its entrypoint (`tests/k8s/race_job.py`, outside `src/`) fits a session, tags its parent run `race.ready`, waits (with a timeout) until both parent runs carry the tag, then calls `promote`. Each `promote` reads the champion at its start and re-checks only after its refits (seconds), so the two promotions overlap. The test asserts that exactly one succeeded and one failed with `ConcurrentPromotionError`. The experiment is shared through D9.
  - Each test uses a unique namespace, and the suite deletes its namespaces' experiments and models at the end.
- **CI:** an optional `workflow_dispatch` workflow with `helm/kind-action` runs `up.sh` and `pytest -m k8s`.

## Risks / Trade-offs

- [Two RayClusters at once on 12 CPUs / 30 GB] → every pod sets CPU and memory `requests` **and** `limits`:
  - each Ray node gets `object-store-memory` (e.g. 512 MB) and a `/dev/shm` `emptyDir{medium: Memory, sizeLimit}` slightly larger;
  - pods set `OMP_NUM_THREADS` to their CPU limit, so the driver's unrestricted refits stay inside the head pod's limit (trials set their own);
  - the concurrency test uses tiny budgets through the D11 flags (e.g. 2 trials, a step budget of 20).
- [A 4-vCPU / 16 GB hosted CI runner, of which the control plane and services request ~1.5 CPU] → Ray pods request far less than their limits (head 100m / 512Mi, workers 250m / 1Gi), so the two concurrent race RayJobs fit; each worker sets `num-cpus: 2` explicitly so Ray's logical CPUs do not follow the small request.
- [Barrier timing] → a readiness barrier alone only makes overlap likely. The race job also wraps its client's two champion-alias reads in a test-only handshake: both jobs finish their initial read before either continues, and the designated loser re-checks only after the alias moved. The order is therefore deterministic, and the handshake's timeouts give a clear message if a job never gets there.
- [KubeRay ↔ Ray 2.60 compatibility, including Ray 2.61's auth defaults] → pin chart and app version, and have `up.sh` print both versions.
- [MLflow server drifting from the client] → pin to `uv.lock`'s version, and `up.sh` compares them.
- [SeaweedFS S3 compatibility gaps] → only basic object put/get/list and bucket creation are used. The overlay can be swapped for RustFS or Garage if a gap appears.
- [RayJob startup (~30-60 s per cluster)] → acceptable for an opt-in suite.
- [Remaining compare-and-set window (D8.6)] → documented. Scheduler serialization is the contract.
- [The test environment is something extra to maintain] → it is entirely outside the library and opt-in.

## Migration Plan

- No breaking changes for existing users. Promotion without contention, local storage and the single-machine demo are unchanged. New version tags (`baseline_champion_version`) are additive, and older versions simply lack them.
- **Rollout:**
  1. library changes (S3, `RAY_STORAGE`, experiment race, promotion), each with default-suite tests;
  2. demo;
  3. `deploy/` and the `k8s` suite;
  4. docs.
- **Rollback:** revert. The tags are additive.

## Open Questions

- Whether to record the S3 endpoint host (never credentials) on the parent run for provenance. It is additive and can be decided during implementation.
- The exact KubeRay release to pin. Any release supporting Ray 2.60 satisfies the design; confirm in task 4.4.
