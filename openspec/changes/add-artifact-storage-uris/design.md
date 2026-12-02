# Design

## Context

- `HPOSearchCV.fit` validates every parameter in `_validate_parameters` (plus `check_cv`, `check_scoring` and the distribution checks), materializes the folds, then calls `tracking.ensure_experiment(client, experiment_name)` and opens the parent run. Nothing is recorded before `ensure_experiment`, which creates the experiment as a side effect.
- MLflow decides where artifacts go from the experiment's `artifact_location`, which is fixed when the experiment is created. `ensure_experiment` creates experiments without one, so artifacts land at the tracking store's default location. All artifact I/O goes through `MlflowClient`:
  - `log_artifact` for `trials.jsonl` in `fit`;
  - `log_artifacts` for the models saved by `promote`;
  - `download_artifacts` and `list_artifacts` when a warm or greedy `fit` loads its parents' trials tables.
- Ray Tune writes trial results under `RunConfig.storage_path`, which defaults to `~/ray_results`. `tracking.mlflow_run_config` builds the `RunConfig` and never sets it.
- MLflow and Ray resolve URIs through their own backends: MLflow uses its artifact repositories (boto3 for S3, google-cloud-storage for GCS, and so on); Ray uses pyarrow.fs, with fsspec as a fallback.

## Goals / Non-Goals

**Goals:**
- One flat, scikit-learn-style parameter per store, holding a URI string. Every backend the libraries already support comes for free.
- Fail fast and record nothing when storage is misconfigured.
- Keep today's behavior byte-for-byte when nothing is set.

**Non-Goals:**
- Our own `ArtifactStore` abstraction or plugin registry. "Other backends" means anything MLflow or Ray can already address.
- Moving or migrating the artifacts of existing experiments.
- Configuring the tracking or registry backend. `tracking_uri` and `MLFLOW_TRACKING_URI` already cover that.
- Locking promotion across machines. The promotion `FileLock` stays per-machine (see Risks).

## Decisions

**D1. Flat URI parameters, passed through.** `HPOSearchCV(..., artifact_location=None, storage_path=None)`:
- `artifact_location` is passed to `create_experiment(name, artifact_location=…)`.
- `storage_path` is passed to `tune.RunConfig(storage_path=…)`.

The names are the MLflow and Ray parameter names, so users can look them up in those libraries' docs. As with every other parameter, `__init__` stores them verbatim and `fit` validates them.
- Alternative considered: one `storage=` dict or a storage object. Scikit-learn estimators take flat, plain-valued parameters, and the two locations belong to different libraries with different URI support, so one combined setting would hide which library resolves which URI.
- Alternative considered: a protocol with local and S3 implementations. It duplicates what both libraries do and has to be threaded through MLflow anyway.

**D2. Checks run with the other parameter validation.** A new `storage.check(artifact_location, storage_path)` is called from `_validate_parameters`, so a rejected `fit` records nothing, like every other invalid parameter:
1. Parse each URI's scheme. A plain path or `file:` counts as local. A URI with user info or a query string is rejected, and the error does not echo the URI.
2. **Artifact location** (resolved by MLflow's artifact repositories): check the scheme against a known table, e.g. `s3`→`boto3`, `gs`→`google-cloud-storage`, `wasbs`/`abfss`→`azure-storage-blob`, `hdfs`→`pyarrow`, `mlflow-artifacts`/`http(s)`→none. Unknown schemes are rejected. Import the scheme's client module; if that fails, raise an error naming the pip extra.
3. **Ray storage path** (resolved by pyarrow's filesystems, where S3, GCS and HDFS are built in): only check the scheme against the schemes pyarrow supports. No extra import check is needed.

The check does not write a probe object. Network reachability problems surface on first write and fail the parent run like any other failure after it opens. Probing would need credentials and write permission just to start, and would leave junk objects behind.

**D3. Unset means omit.** When a parameter is `None`, the keyword is not passed at all, so MLflow and Ray keep their own defaults. The parent run still records the resolved values: `artifact_location` read back from the experiment, and Ray's resolved default storage path (its expanded `~/ray_results`).

**D4. An existing experiment must match.** `ensure_experiment(client, name, artifact_location)`:
- no experiment with that name → create it, passing `artifact_location` only when set;
- an existing experiment and `artifact_location` is `None` → use it as is;
- an existing experiment and `artifact_location` set → compare it with the experiment's location after normalizing both (local paths become absolute `file:` URIs; a trailing `/` is ignored). On a mismatch, raise before anything is recorded, naming both locations and suggesting a new `experiment_name`.

The lookup is read-only, so the error still leaves nothing recorded.
- Alternative considered: ignore the mismatch and record the experiment's actual location (the earlier plan). A scikit-learn parameter that is silently not honored is surprising, and artifacts would land somewhere the user did not ask for.
- Alternative considered: warn and continue. Same problem; the warning is easy to miss in a long session.

**D5. Optional extras.** `pyproject.toml` gains `[project.optional-dependencies] s3 = ["boto3"]` and `gcs = ["google-cloud-storage"]`. Azure and others are documented as "install the package MLflow or Ray asks for". The core install does not grow.

**D6. Recording.** `ParentRunInfo` gains the two resolved locations, and `open_parent` logs them as the `artifact_location` and `storage_path` params. They can never carry secrets, because D2 rejects URIs with user info or query strings.

## Risks / Trade-offs

- [Rejecting a mismatched existing experiment breaks a script that changes `artifact_location` but keeps `experiment_name`] → Intended. The error says why and suggests a new `experiment_name`; the README explains that an experiment's location is fixed when it is created.
- [Multi-machine sessions with SQLite tracking or the local promotion lock still need a shared tracking server] → The README states that shared artifact storage alone is not enough: sessions on different machines need a shared `tracking_uri`, and promotion locking is per-machine. A cross-host lock is out of scope.
- [Cloud tests in CI] → Tests stay offline: local temp-dir URIs exercise the real path, and S3 is covered by monkeypatching the import check plus a `file://` round-trip. No moto dependency unless it is trivially available.

## Migration Plan

Additive. Existing code that passes neither parameter behaves exactly as before. Rollback: revert the change; experiments created with a custom location keep working, because MLflow stores the location with the experiment.
