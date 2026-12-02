# Tasks

## 1. Parameters

- [ ] 1.1 Add `artifact_location` and `storage_path` (`str | None`, default `None`) to `HPOSearchCV.__init__`, stored verbatim, with class docstring entries; verify with `tests/test_search.py` cases that `get_params()` includes both, `clone` preserves them, and constructing with `ftp2://x` does not raise

## 2. Storage checks

- [ ] 2.1 Create `src/hpo_template/storage.py` with scheme parsing, rejection of URIs with user info or query strings (without echoing them), the artifact-location scheme→client-module table with import checks naming the pip extra, and a scheme-only check for the Ray storage path; verify with unit tests for a local path, `file:`, `s3://` (client present and monkeypatched-missing), an unknown scheme for each parameter, and a URI carrying credentials (the secret is absent from the error)
- [ ] 2.2 Call the check from `_validate_parameters`; verify with a search test that a rejected `fit` leaves the tracking store with no experiment and no runs
- [ ] 2.3 Extend `tracking.ensure_experiment` with `artifact_location`: pass it to `create_experiment` only when set, and for an existing experiment compare normalized locations and raise on a mismatch; verify with tests that the same location (given once as a relative path and once as a `file:` URI) is accepted, a different location is rejected with no parent run created, and `None` accepts any existing experiment

## 3. Wiring and recording

- [ ] 3.1 Pass `artifact_location` from `fit` to `ensure_experiment`; verify with a test that `trials.jsonl` from `fit` and the `model/` artifacts from `promote` land under a configured temp-dir location
- [ ] 3.2 Pass `storage_path` into the `tune.RunConfig` built by `tracking.mlflow_run_config` only when set; verify with a test that trial result directories appear under the configured temp dir
- [ ] 3.3 Add both resolved locations to `ParentRunInfo` and log them as `artifact_location` and `storage_path` params in `open_parent` (defaults included); verify with a test reading both params back, for both the configured and the default case
- [ ] 3.4 Verify that a warm search reads its parent's `trials.jsonl` from a non-default artifact location (two searches sharing a tracking store and a temp-dir location, the second with `parents=[s1.parent_run_id_]`)

## 4. Dependencies and docs

- [ ] 4.1 Add `s3` (`boto3`) and `gcs` (`google-cloud-storage`) optional extras to `pyproject.toml` and update `uv.lock`; verify that `uv sync --locked` succeeds and `uv sync --extra s3` installs boto3
- [ ] 4.2 Add a README "Shared storage" section: both parameters with examples, credentials via the environment, an experiment's location being fixed when it is created (use a new `experiment_name` to switch), a smoke test before large runs, and that multiple machines also need a shared `tracking_uri`; verify with a test that runs the README example against local temp-dir URIs
- [ ] 4.3 Run the full suite (`uv run pytest -q`) and the demo unchanged (no storage parameters); verify both pass with the same behavior and the same data versions as before
