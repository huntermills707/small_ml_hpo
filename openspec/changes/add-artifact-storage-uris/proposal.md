# Proposal

## Why

Every session writes its artifacts (the trials table, and the models that `promote` logs and registers) and Ray's per-trial results to the local disk of the machine that calls `fit`. That rules out sharing state between machines or teammates. It also rules out running trials across a multi-node Ray cluster, where every node must reach the trial-results storage (see `configure-trial-resources`). MLflow and Ray already address object stores and network filesystems by URI, so exposing those URIs as search parameters gives local, `s3://`, `gs://` and other backends with almost no new code.

## What Changes

- Two new `HPOSearchCV` constructor parameters. Both are URI strings that default to `None`, and both are named after the MLflow and Ray parameters they feed:
  - `artifact_location`: where MLflow stores the session's artifacts (the trials table, and the models logged by `promote`). Any URI MLflow supports, e.g. a local path, `s3://bucket/prefix`, `gs://…`, `wasbs://…`, or `mlflow-artifacts:` through a tracking server.
  - `storage_path`: where Ray Tune writes trial results. Any URI Ray supports, e.g. a local or NFS path, `s3://…` or `gs://…`.
- Like every other parameter, they are stored as given and validated when `fit` is called, so `get_params`, `set_params` and `clone` work unchanged.
- `None` keeps today's behavior: MLflow's default location for the tracking store, and Ray's default local results directory. This is not a breaking change.
- `fit` checks the storage settings before anything is recorded, and rejects:
  - an unsupported URI scheme;
  - an artifact-location scheme whose client library is missing (the error names the package to install);
  - a URI that carries credentials (user info or a query string); the error does not echo the secret;
  - an `artifact_location` that differs from the location of an existing experiment with the same `experiment_name`. MLflow fixes an experiment's location when it is created, so the parameter could not be honored; the error suggests a new `experiment_name`.
- Credentials are never parameters. They come from each backend's standard environment and credential chain (e.g. `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`).
- Optional dependency extras for the common cloud backends (`s3`, `gcs`).
- The parent run records the resolved artifact location and Ray storage path.

## Capabilities

### New Capabilities
- `artifact-storage`: where session artifacts and trial results are stored, how each location is set on the search estimator (a URI), what `fit` checks before recording anything, and what the session records about it.

### Modified Capabilities
<!-- None: experiment-tracking's requirements (what is recorded) are unchanged; only where it is stored becomes configurable. -->

## Impact

- `src/hpo_template/search.py`: two constructor parameters and docstring entries; the storage check runs in `fit` with the other parameter validation, before the experiment is looked up or created; the values are passed through.
- New `src/hpo_template/storage.py`: the URI checks.
- `src/hpo_template/tracking.py`: `ensure_experiment` creates the experiment with `artifact_location` and checks an existing experiment's location; `mlflow_run_config` passes `storage_path` to `tune.RunConfig`; `ParentRunInfo`/`open_parent` record both locations.
- `pyproject.toml`: optional extras `s3` (`boto3`) and `gcs` (`google-cloud-storage`); `uv.lock`.
- `README.md`: a "Shared storage" section.
- Tests: local temp-dir URIs and monkeypatched S3 import checks. CI needs no cloud credentials.
- Order: this change lands before `configure-trial-resources`, which warns when a multi-node session keeps its trial results on local storage.
