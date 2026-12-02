# Proposal

## Why

Today every session writes its artifacts (the `trials.jsonl` table, the refit champion model) and Ray's per-trial results to the local disk of whatever machine runs `hpo run`. That rules out sharing state between machines or teammates. It also rules out running trials across several machines: a multi-node Ray cluster needs storage that every node can reach (see the `configure-trial-resources` change). Object stores and network filesystems are already addressable by URI in both MLflow and Ray, so exposing those URIs gives us local, `s3://`, `gs://` and other backends with almost no new code.

## What Changes

- New user-config fields and CLI flags that set:
  - **artifact location**: where MLflow stores session artifacts (trials table, refit models). Any URI MLflow supports, e.g. a local path, `s3://bucket/prefix`, `gs://…`, `wasbs://…`, or `mlflow-artifacts:` through a tracking server.
  - **Ray storage path**: where Ray Tune writes trial results. Any URI Ray supports, e.g. a local or NFS path, `s3://…` or `gs://…`.
- When left unset, both keep today's behavior (MLflow's default location next to the tracking store, and Ray's default local results directory). This is not a breaking change.
- Storage settings are checked before anything is recorded: an unsupported URI scheme fails the session, and so does an artifact-location scheme whose client library is missing (the error names the package to install). Moving an existing experiment between backends is out of scope: users smoke-test their storage settings before large runs.
- Credentials are never part of the config. They come from each backend's standard environment and credential chain (e.g. `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`).
- Optional dependency extras for the common cloud backends (`s3`, `gcs`).
- The parent run records the resolved artifact location and Ray storage path.

## Capabilities

### New Capabilities
- `artifact-storage`: where session artifacts and trial results are stored, how that location is configured (URI), what is checked before a session starts, and what the session records about it.

### Modified Capabilities
<!-- None: experiment-tracking's requirements (what is recorded) are unchanged; only where it is stored becomes configurable. -->

## Impact

- `src/hpo_template/config.py`: new optional `UserConfig` fields.
- `src/hpo_template/cli.py`: new flags.
- `src/hpo_template/tracking.py`: experiment creation with `artifact_location`; the stored locations are recorded.
- New `src/hpo_template/storage.py`: the storage checks.
- `src/hpo_template/session.py`: the checks run before the experiment is looked up or created; the Ray `storage_path` is passed through.
- Overlaps with the other planned changes in `config.py`, `cli.py` and `session.py`. This change has no hard dependency on them; they are best applied in the order storage → resources → models (`add-model-adapters`) → holdout → classification (`add-classification`).
- `pyproject.toml`: optional extras `s3` (`boto3`) and `gcs` (`google-cloud-storage`); `uv.lock`.
- `user_config.py`, `README.md`: documented fields.
- Tests: local-path and moto-backed or monkeypatched S3 checks. CI needs no cloud credentials.
