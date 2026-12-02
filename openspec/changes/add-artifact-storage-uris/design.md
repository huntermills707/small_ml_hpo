# Design

## Context

- MLflow decides where artifacts go from the experiment's `artifact_location`, which is fixed when the experiment is created. `tracking.ensure_experiment` currently creates experiments without one, so artifacts land beside the SQLite store. All artifact I/O goes through `MlflowClient`:
  - `log_artifact` for `trials.jsonl`;
  - `log_artifacts` for the refit model;
  - `download_artifacts` and `list_artifacts` when loading parent sessions.
- Ray Tune writes trial results under `RunConfig.storage_path`, which defaults to `~/ray_results`. The session builds the `RunConfig` in `tracking.mlflow_run_config` and never sets `storage_path`.
- MLflow and Ray resolve URIs through their own backends: MLflow uses its artifact repositories (boto3 for S3, google-cloud-storage for GCS, and so on); Ray uses pyarrow.fs, with fsspec as a fallback.

## Goals / Non-Goals

**Goals:**
- One URI setting per store. Every backend the libraries already support comes for free.
- Fail fast and record nothing when storage is misconfigured.
- Keep today's behavior byte-for-byte when nothing is configured.

**Non-Goals:**
- Our own `ArtifactStore` abstraction or plugin registry. "Other backends" means anything MLflow or Ray can already address.
- Moving or migrating artifacts of existing experiments, or detecting that an existing experiment's artifact location differs from the configured one. An experiment's location is fixed when it is created; users smoke-test their settings before large runs.
- Configuring the tracking or registry backend. `--tracking-uri` and `MLFLOW_TRACKING_URI` already cover that.
- Locking promotion across machines. The promotion `FileLock` stays per-machine (see Risks).

## Decisions

**D1. URI pass-through, not an abstraction.** New settings:
- `artifact_location` (user config) / `--artifact-location` (CLI) is passed to `create_experiment(name, artifact_location=…)`.
- `storage_path` (user config) / `--storage-path` (CLI) is passed to `tune.RunConfig(storage_path=…)`.

The setting names follow the MLflow and Ray parameter names, so users can look them up in those libraries' docs. Alternative considered: a protocol with local and S3 implementations. It duplicates what both libraries do, it has to be threaded through MLflow anyway, and the user chose plain URIs.

**D2. Preflight before anything is recorded.** A new `storage.check(artifact_location, storage_path)` runs right after `settings.validate()` and `assert_scorable`. It runs before `ensure_experiment`, which would otherwise create the experiment as a side effect:
1. Parse each URI's scheme. A plain path or `file:` counts as local. A URI with user info or a query string is rejected, and the error does not echo the URI.
2. **Artifact location** (resolved by MLflow's artifact repositories): check the scheme against a known table, e.g. `s3`→`boto3`, `gs`→`google-cloud-storage`, `wasbs`/`abfss`→`azure-storage-blob`, `hdfs`→`pyarrow`, `mlflow-artifacts`/`http(s)`→none. Unknown schemes are rejected. Import the scheme's client module; if that fails, raise an error naming the pip extra.
3. **Ray storage path** (resolved by pyarrow's filesystems, where S3, GCS and HDFS are built in): only check the scheme against the schemes pyarrow supports. No extra import check is needed.

The check does not write a probe object. Network reachability problems surface on first write and fail the parent run under the existing D11 rule. Probing would need credentials and write permission just to start, and would leave junk objects behind.

**D3. Unset means omit.** When a setting is `None`, the kwarg is not passed at all, so MLflow and Ray keep their own defaults. The parent run records the resolved values: `artifact_location` is read back from the experiment, and the storage path is Ray's resolved default, i.e. its expanded `~/ray_results`.

**D4. Optional extras.** `pyproject.toml` gains `[project.optional-dependencies] s3 = ["boto3"]` and `gcs = ["google-cloud-storage"]`. Azure and others are documented as "install the package MLflow/Ray asks for". The core install does not grow.

**D5. Recording.** The parent run gets two params, `artifact_location` and `storage_path`, logged in `open_parent`. They can never carry secrets, because D2 rejects URIs with user info or query strings.

## Risks / Trade-offs

- [Experiment `artifact_location` is fixed at creation; a changed setting is silently ignored for an existing experiment] → Accepted. The README documents it: use a new `experiment_name` to change backends.
- [Multi-machine sessions with SQLite tracking or the local promotion lock still need a shared tracking server] → The README states that shared artifact storage alone is not enough: concurrent sessions from different machines need a shared tracking URI, and promotion locking is per-machine. A cross-host lock is out of scope.
- [Cloud tests in CI] → Tests stay offline: local temp-dir URIs exercise the real path, and S3 is covered by monkeypatching the import check plus a `file://` round-trip. No moto dependency unless it is trivially available.
