# Design

## Context

- `HPOSearchCV.fit` validates every parameter in `_validate_parameters` (plus `check_cv`, `check_scoring` and the distribution checks), materializes the folds, then calls `tracking.ensure_experiment(client, experiment_name)` and opens the parent run. Nothing is recorded before `ensure_experiment`, which creates the experiment as a side effect.
- MLflow decides where artifacts go from the experiment's `artifact_location`, which is fixed when the experiment is created. `ensure_experiment` creates experiments without one, so artifacts land at the tracking store's default location. All artifact I/O goes through `MlflowClient`:
  - `log_artifact` for `trials.jsonl` in `fit`;
  - `log_artifacts` for the models saved by `promote`;
  - `download_artifacts` and `list_artifacts` when a warm or greedy `fit` loads its parents' trials tables.
- Ray Tune writes trial results under `RunConfig.storage_path`. `tracking.mlflow_run_config` builds the `RunConfig` and never sets it. When it is unset, `RunConfig.__post_init__` (Ray 2.60) resolves it to the deprecated `RAY_STORAGE` environment variable if set, else `~/ray_results` expanded.
- MLflow and Ray resolve URIs through their own backends: MLflow through its artifact-repository registry (boto3 for `s3`, `azure-storage-blob` for `wasbs`, `azure-storage-file-datalake` for `abfss`, and so on, plus plugins); Ray through `pyarrow.fs.FileSystem.from_uri` only (`ray/train/_internal/storage.py`, `get_fs_and_path`). Ray has no fsspec fallback for URIs: a scheme pyarrow does not know (e.g. fsspec-only `memory://`) is rejected unless a `storage_filesystem` object is passed, which this change does not expose.
- MLflow keeps an absolute local `artifact_location` as given when it creates an experiment (`resolve_uri_if_local` only absolutizes relative paths), so a read-back location is not necessarily a `file:` URI.
- Ray logs the raw `RAY_STORAGE` value at INFO level whenever a `RunConfig` is built without a `storage_path` (`ray/air/config.py`).
- Only local storage can be tested here. CI has no cloud credentials, and no cloud backend is a current requirement.

**Limitation: local storage only.** The supported and tested storage is local: plain paths and `file:` URIs, including shared mounts such as NFS. Sharing state across machines therefore means a filesystem mounted at the same path on every machine. Remote backends are an extension point (D2) that this project neither ships, tests nor supports; a registration only lets `fit` accept the scheme.

## Goals / Non-Goals

**Goals:**
- One flat, scikit-learn-style parameter per store, holding a URI string.
- Ship and test only local storage, and make adding a remote backend a small, local declaration rather than an edit to the checking code.
- Fail fast and record nothing when storage is misconfigured.
- When nothing is set, leave every destination exactly where MLflow and Ray put it today; the only addition is the two new provenance params on the parent run (D7).

**Non-Goals:**
- Our own I/O layer. A registered backend does no I/O; MLflow and Ray still read and write through their own backends. "Supporting" a scheme means `fit` accepts and checks it.
- Built-in or tested remote backends, and optional dependency extras for them.
- Moving or migrating the artifacts of existing experiments.
- Configuring the tracking or registry backend. `tracking_uri` and `MLFLOW_TRACKING_URI` already cover that.
- Locking promotion across machines. The promotion `FileLock` stays per-machine (see Risks).

## Decisions

**D1. Flat URI parameters, passed through.** `HPOSearchCV(..., artifact_location=None, storage_path=None)`:
- `artifact_location` is passed to `create_experiment(name, artifact_location=…)`.
- `storage_path` is passed to `tune.RunConfig(storage_path=…)`.

The names are the MLflow and Ray parameter names, so users can look them up in those libraries' docs. As with every other parameter, `__init__` stores them verbatim and `fit` validates them.
- Alternative considered: one `storage=` dict or a storage object. Scikit-learn estimators take flat, plain-valued parameters, and the two locations belong to different libraries with different URI support, so one combined setting would hide which library resolves which URI.

**D2. A small backend registry.** `storage.py` holds a module-level registry keyed by URI scheme:

```python
@dataclass(frozen=True)
class StorageBackend:
    scheme: str                      # e.g. "s3"
    client_module: str | None = None # imported by the check, e.g. "boto3"
    package: str | None = None       # named in the error, e.g. "boto3"
    artifact_location: bool = True   # MLflow can resolve this scheme
    storage_path: bool = True        # Ray (pyarrow.fs) can resolve this scheme

def register_backend(backend: StorageBackend) -> None: ...
```

- The only built-in backend is local: plain paths and `file:` URIs, for both parameters. A shared mount (NFS and the like) is local storage and needs nothing else.
- A remote backend is one `register_backend(...)` call, made in the driver process before `fit` (e.g. at the top of the user's script). Registering a scheme again replaces it. The README registers S3 as the worked example (`client_module="boto3"` for MLflow; Ray needs nothing extra since pyarrow has S3 built in), and lists the client packages for `gs`, `wasbs`, `abfss` and `mlflow-artifacts` (none) as pointers, without shipping them. The README states that `storage_path=True` is only meaningful for schemes `pyarrow.fs.FileSystem.from_uri` accepts (e.g. `s3`, `gs`, `hdfs`); registering any other scheme for the trial-results storage makes `fit` accept it, but Ray will then fail when it opens the path.
- The registry is process-global, not a search parameter, so search parameters stay plain values and `clone`/`get_params` are unaffected. Only the driver runs the check, so worker processes need no registration.
- Alternative considered: a built-in table of every scheme MLflow and Ray accept (the earlier plan). It ships entries nobody can test here, goes stale as the libraries add schemes, and needs a code edit for each addition.
- Alternative considered: accepting any scheme MLflow's registry knows (`get_registered_artifact_repositories()`). It is MLflow-only, says nothing about Ray or client packages, and uses a private-looking module path.
- Alternative considered: an `ArtifactStore` protocol with our own implementations. It duplicates what both libraries already do and has to be threaded through MLflow anyway.

**D3. Checks run with the other parameter validation.** `storage.check(artifact_location, storage_path)` is called from `_validate_parameters`, so a rejected `fit` records nothing, like every other invalid parameter. When `storage_path` is `None` and `RAY_STORAGE` is set, `RAY_STORAGE` is checked in its place, as the trial-results storage, before any `RunConfig` is built; that way it can neither carry credentials into the parent run nor reach Ray's INFO log of it (errors name `RAY_STORAGE` and do not echo it). For each URI that is set:
1. Parse the scheme. A plain path (including a Windows drive path) or `file:` is local.
2. Reject a URI with user info or a query string, for any scheme. The error states that credentials must come from the environment and does not echo the URI.
3. Look up the scheme. Unregistered → reject, naming the scheme and pointing at `register_backend`. Registered but not allowed for this parameter (e.g. `artifact_location=False`) → reject, naming the parameter.
4. If the backend names a `client_module`, import it; if that fails, raise naming `package`.

The check does not write a probe object. Network reachability problems surface on first write and fail the parent run like any other failure after it opens. Probing would need credentials and write permission just to start, and would leave junk objects behind.

**D4. Unset means omit.** When a parameter is `None`, the keyword is not passed at all, so MLflow and Ray keep their own defaults. The parent run still records the resolved values (D7).

**D5. An existing experiment must match.** `ensure_experiment(client, name, artifact_location)`:
- no experiment with that name → create it, passing `artifact_location` only when set;
- an existing experiment and `artifact_location` is `None` → use it as is;
- an existing experiment and `artifact_location` set → compare it with the experiment's location after normalizing both (local paths become absolute `file:` URIs; a trailing `/` is ignored). On a mismatch, raise before anything is recorded, naming both locations and suggesting a new `experiment_name`. The experiment's existing location did not go through D3, so it is shown redacted (user info and query string removed) by `storage.redact`.

The lookup is read-only, so the error still leaves nothing recorded.
- Alternative considered: ignore the mismatch and record the experiment's actual location. A scikit-learn parameter that is silently not honored is surprising, and artifacts would land somewhere the user did not ask for.
- Alternative considered: warn and continue. Same problem; the warning is easy to miss in a long session.

**D6. No dependencies added.** No optional extras: a remote backend's client package is installed by whoever registers it, and the check names it when it is missing.

**D7. Recording.** `ParentRunInfo` gains the two resolved locations, and `open_parent` logs them as the `artifact_location` and `storage_path` params:
- `artifact_location`: read back from the experiment, so the tracking store's default is recorded when nothing was set, then normalized the same way as in D5 (local paths become absolute `file:` URIs) and redacted with `storage.redact`, since a server-provided default never went through D3;
- `storage_path`: resolved by Ray itself, so its own defaulting (`RAY_STORAGE`, else `~/ray_results`) is recorded rather than a hard-coded default. The session's real `RunConfig` cannot be built before `open_parent` (its MLflow callback needs the parent run ID), so `tracking.resolve_storage_path(storage_path)` reads `tune.RunConfig(storage_path=storage_path).storage_path` from a throwaway `RunConfig` with no callbacks. Neither value can carry secrets: `artifact_location` and `storage_path` (or `RAY_STORAGE` in its place) are checked by D3, and the experiment's read-back location is redacted.

## Risks / Trade-offs

- [Remote backends are untested by this project] → Stated in the README. The registry, its checks and the error paths are tested with fake registered schemes; MLflow and Ray own the actual remote I/O and test it themselves. Users should run a small smoke session against a new backend before a large one. Ray only resolves schemes pyarrow knows, so the README warns that a registration cannot make an arbitrary scheme usable as trial-results storage.
- [`RAY_STORAGE` is now validated, so a session that ran with a remote `RAY_STORAGE` is rejected unless that scheme is registered] → Intended: an unvalidated remote default would bypass the credentials check. `RAY_STORAGE` is deprecated by Ray; the error points at `storage_path` and `register_backend`.
- [A registration forgotten in one script makes `fit` reject a URI that worked in another] → The error names the scheme and `register_backend`, so the fix is obvious.
- [Rejecting a mismatched existing experiment breaks a script that changes `artifact_location` but keeps `experiment_name`] → Intended. The error says why and suggests a new `experiment_name`; the README explains that an experiment's location is fixed when it is created.
- [Multi-machine sessions with SQLite tracking or the local promotion lock still need a shared tracking server] → The README states that shared artifact storage alone is not enough: sessions on different machines need a shared `tracking_uri`, and promotion locking is per-machine. A cross-host lock is out of scope.

## Migration Plan

Additive. Existing code that passes neither parameter behaves exactly as before. Rollback: revert the change; experiments created with a custom location keep working, because MLflow stores the location with the experiment.
