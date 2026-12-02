# Tasks

## 1. Configuration surface

- [ ] 1.1 Add optional `artifact_location` and `storage_path` (str | None, default None) to `UserConfig` and `UserConfig.from_module`; verify with a `tests/test_config.py` case that loads a module with and without them
- [ ] 1.2 Add `--artifact-location` and `--storage-path` to `hpo run`, overriding the user-config values; verify with a `tests/test_cli.py` case asserting the CLI value wins

## 2. Storage preflight

- [ ] 2.1 Create `src/hpo_template/storage.py` with scheme parsing, rejection of URIs with user info or query strings (without echoing them), the artifact-location scheme→client-module table with import checks naming the pip extra, and a scheme-only check for the Ray storage path; verify with unit tests for local path, `file:`, `s3://` (client present and monkeypatched-missing), an unknown scheme for each setting, and a URI carrying credentials (the secret is absent from the error)
- [ ] 2.2 Call the preflight in `session.run` right after `settings.validate()`/`assert_scorable` and before `ensure_experiment`; verify with a session test that a rejected location leaves the tracking store with no experiment and no runs

## 3. Wiring and recording

- [ ] 3.1 Pass `artifact_location` to `create_experiment` in `tracking.ensure_experiment` only when set; verify with a test that `trials.jsonl` and the `model/` artifacts land under a configured temp-dir location
- [ ] 3.2 Pass `storage_path` into the `tune.RunConfig` built by `tracking.mlflow_run_config` only when set; verify with a test that trial result directories appear under the configured temp dir
- [ ] 3.3 Log the resolved `artifact_location` and `storage_path` params on the parent run (defaults included); verify with a test reading both params back, for both the configured and the default case
- [ ] 3.4 Verify a warm session reads its parent's `trials.jsonl` from a non-default artifact location (session test with two sessions sharing a temp-dir location)

## 4. Dependencies and docs

- [ ] 4.1 Add `s3` (`boto3`) and `gcs` (`google-cloud-storage`) optional extras to `pyproject.toml` and update `uv.lock`; verify that `uv sync --locked` succeeds and `uv sync --extra s3` installs boto3
- [ ] 4.2 Document both settings in `user_config.py` comments and the README "Adapting the template" table, plus a "Shared storage" note: credentials via the environment, an experiment's location being fixed when it is created (use a new `experiment_name` to switch), a smoke test before large runs, and that multiple machines also need a shared tracking URI; verify the README example commands run against a local temp-dir URI
- [ ] 4.3 Run the full suite (`uv run pytest -q`) and the demo unchanged (no storage settings); verify both pass with the same behavior and the same data versions as before
