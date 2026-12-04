# Proposal

## Why

Every session writes its artifacts (the trials table, and the models that `promote` logs and registers) and Ray's per-trial results to the local disk of the machine that calls `fit`, under fixed default locations. That rules out sharing state between machines or teammates. It also rules out running trials across a multi-node Ray cluster, where every node must reach the trial-results storage (see `configure-trial-resources`). MLflow and Ray already address shared filesystems and object stores by URI, so exposing those URIs as search parameters, plus a small extension point for remote backends, covers this with little new code.

## What Changes

- Two new `HPOSearchCV` constructor parameters. Both are URI strings that default to `None`, and both are named after the MLflow and Ray parameters they feed:
  - `artifact_location`: where MLflow stores the session's artifacts (the trials table, and the models logged by `promote`).
  - `storage_path`: where Ray Tune writes trial results.
- Like every other parameter, they are stored as given and validated when `fit` is called, so `get_params`, `set_params` and `clone` work unchanged.
- **Limitation:** only local storage is supported and tested. Sharing across machines means a filesystem mounted at the same path everywhere.
- Only local storage is built in: plain paths and `file:` URIs, which includes shared mounts such as NFS. Remote backends (e.g. `s3://`, `gs://`, `wasbs://`, `mlflow-artifacts:`) are added by registering a storage backend: one small declaration naming the URI scheme, the client package MLflow or Ray needs for it, and which of the two locations it may be used for. MLflow and Ray do the actual I/O; the registration only tells `fit` which schemes to accept and what to check. The README shows how to register S3 as the worked example. Registered remote backends are an unsupported, untested extension point; for the trial-results storage, Ray only resolves schemes pyarrow supports.
- `None` keeps today's destinations unchanged: MLflow's default location for the tracking store, and Ray's default results directory (including `RAY_STORAGE`, now checked like `storage_path`). The parent run gains two params; nothing else changes.
- `fit` checks the storage settings before anything is recorded, and rejects:
  - a URI scheme with no registered backend (the error says how to register one);
  - a registered backend whose client package is not installed (the error names the package);
  - a URI that carries credentials (user info or a query string), in either parameter or in `RAY_STORAGE`; the error does not echo the secret;
  - an `artifact_location` that differs from the location of an existing experiment with the same `experiment_name`. MLflow fixes an experiment's location when it is created, so the parameter could not be honored; the error suggests a new `experiment_name`.
- Credentials are never parameters. They come from each backend's standard environment and credential chain (e.g. `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`).
- The parent run records the resolved artifact location (normalized, with any credentials stripped) and Ray storage path.

## Capabilities

### New Capabilities
- `artifact-storage`: where session artifacts and trial results are stored, how each location is set on the search estimator (a URI), how storage backends are registered, what `fit` checks before recording anything, and what the session records about it.

### Modified Capabilities
<!-- None: experiment-tracking's requirements (what is recorded) are unchanged; only where it is stored becomes configurable. -->

## Impact

- `src/hpo_template/search.py`: two constructor parameters and docstring entries; the storage check runs in `fit` with the other parameter validation, before the experiment is looked up or created; the values are passed through.
- New `src/hpo_template/storage.py`: the backend registry (`StorageBackend`, `register_backend`), the built-in local backend, and the URI checks.
- `src/hpo_template/tracking.py`: `ensure_experiment` creates the experiment with `artifact_location` and checks an existing experiment's location; `mlflow_run_config` passes `storage_path` to `tune.RunConfig`; a new `resolve_storage_path` reads Ray's resolved default; `ParentRunInfo`/`open_parent` record both locations.
- No new dependencies and no optional extras: remote backends need their client package installed by the user.
- `README.md`: a "Shared storage" section, including registering S3 as an example.
- Tests: local temp-dir paths and `file:` URIs end to end; the registry and its checks with fake registered schemes. Remote backends are not exercised; CI needs no cloud credentials.
- Order: this change lands before `configure-trial-resources`, which warns when a multi-node session keeps its trial results on non-shared storage.
