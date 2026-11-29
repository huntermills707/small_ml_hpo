# Tasks

## 1. Project setup

- [x] 1.1 Create `pyproject.toml` (uv-managed, `requires-python` pinned to the newest version Ray publishes wheels for; see design D12) with the dependency lower bounds from D12 plus `pytest`. Verify that `uv sync` succeeds and `uv run python -c "import ray, optuna, mlflow, lightgbm, sklearn"` exits 0.
- [x] 1.2 Create the package layout from design D1 (`src/hpo_template/` modules, `user_config.py`, `demo/`, `tests/`) with module docstrings only. Verify that `uv run pytest` collects with no errors.

## 2. Search space

- [x] 2.1 Implement `Param` and space loading in `space.py`, rejecting declared defaults outside bounds or choices. Verify with a unit test for a default of `0.5` on `[0.01, 0.3]`.
- [x] 2.2 Implement `fingerprint`, `contains` and `to_tune`, including the adjusted upper bound for `int`. Verify with unit tests: reordered spaces give the same fingerprint, a changed bound gives a different one, membership at bounds and outside them, and an integer upper bound that can actually be sampled.
- [x] 2.3 Implement `compare` and the compatibility check (removed, added and type-changed names; `fresh` and `defaults` policies; filling in defaults; drop records with the offending hyperparameter; any one parent forcing a fresh start forces the whole session). Verify with a unit test per scenario in `specs/search-space-compatibility/spec.md`.

## 3. Data versioning

- [x] 3.1 Implement snapshot preparation in `data.py`: required-column checks, optional hook, temporal split with configurable windows, and errors naming any empty set. Verify with unit tests on a synthetic nine-month frame (months 1-7 train, 8 validation, 9 test; missing column; empty set; hook dropping rows).
- [x] 3.2 Implement the data version (design D6) and the feature-schema record. Verify with unit tests: identical input gives the same version, shuffled row order gives the same version, a single changed value gives a new version, a changed window length gives a new version, and an added column is recorded without error.

## 4. Seed selection

- [x] 4.1 Implement ranking and selection in `seeds.py`, in the D10 order: eligible trials (completed only), percentile with ties sharing the better rank, age by start time, `gamma` discount and validation, de-duplication by canonical JSON, search-space filter, top-`n` with tie-breaks, shortfall record and provenance. Verify with a unit test per scenario in `specs/seed-selection/spec.md` (percentiles 1.0, 0.75, 0.5, 0.25; single candidate; reordered IDs; invalid `gamma`; de-duplication keeps 0.9; filtering before the cut; shortfall of 4).

## 5. Trials and tuning

- [x] 5.1 Implement the LightGBM trial function and per-round reporting callback in `trainable.py` (design D5), using fixed params from user config and reporting `best_iteration` and the outcome. Verify by running one trial through `tune.Tuner` on a tiny frame: the metric is reported every round and `best_iteration` is present.
- [x] 5.2 Implement the per-mode Tuner builders in `tuning.py`: Optuna with `n_startup_trials = len(seeds) + m` and `constant_liar`, `ConcurrencyLimiter`, ASHA for fresh and warm; `BasicVariantGenerator` with FIFO for greedy; data passed with `tune.with_parameters`. Verify with tests: (a) a sequential warm run with 2 seeds, `m = 3` and a budget of 8 proposes the seeds, then 3 random trials, then TPE (checking the Optuna-startup risk in the design); (b) greedy runs exactly the seeds and no trial is pruned; (c) a fresh run with one clearly bad config prunes it.
- [x] 5.3 Implement session-parameter validation (unknown mode, budget below `m` or `n + m`, missing parents for warm or greedy). Verify with unit tests matching the `specs/hpo-modes/spec.md` scenarios and their error messages.

## 6. Experiment tracking

- [x] 6.1 Implement the parent run in `tracking.py`: every field from the experiment-tracking spec, requested vs. actual mode, fallback reason, explicit `FINISHED`/`FAILED` status with error text, and the pandas version. Verify with tests against a temporary SQLite tracking URI: a completed run, and a failed run that records its error.
- [x] 6.2 Implement child runs nested via `MLflowLoggerCallback` with `mlflow.parentRunId`, plus the `trials.jsonl` trials table built from the `ResultGrid` with provenance. Verify with a test: after a small session, the number of child runs equals the number of table rows, and configs and outcomes match.
- [x] 6.3 Implement loading parent sessions: existence, `FINISHED` status, trials table present, start time. Verify with tests for an unknown ID, a failed parent, and a parent without a trials table, each failing with the error the spec requires.

## 7. Promotion

- [x] 7.1 Implement challenger selection, the champion-runnable check, and the training-length logic from design D8 (reuse the trial's `best_iteration`, or run one validation fit), then refit on training plus validation with the shared seed. Verify with unit tests: no completed trials fails, a champion with a removed hyperparameter fails unless promotion without a baseline is allowed, and a champion value outside current bounds is still refit.
- [x] 7.2 Implement the test-set comparison with margin and direction, and registry handling (design D9): log and register the winner, set the `champion` alias, write version tags with full config, data version, session ID, scores and decision, and record the outcome on the parent run. Verify with tests against a temporary SQLite registry for each decision: first promotion, challenger promoted, champion retained (a new version still created), win within the margin, and promoted without baseline.

## 8. Session orchestration and CLI

- [x] 8.1 Implement `session.run` following design D11, including the warm-to-fresh fallback and greedy failure when there are no usable seeds or a fresh start is forced, and parent status on every error path. Verify with integration tests on a tiny synthetic dataset: fresh, then warm, then greedy complete; a warm session whose seeds are all filtered out falls back to fresh with its reason recorded; a greedy session with a removed hyperparameter fails before any trial runs.
- [x] 8.2 Implement `cli.py` (`hpo run` with `--mode`, `--parents`, `--n`, `--m`, `--budget`, `--gamma`, `--label`, `--policy`, `--allow-no-baseline`, `--config`) and an entry point in `pyproject.toml`. Verify that `uv run hpo run --help` lists every option and that a fresh run started from the CLI on the synthetic config completes.
- [x] 8.3 Write `user_config.py` with commented placeholders for loader, hook, search space, fixed params, metric, columns and windows, and a README section "Adapting the template" explaining each field and the user's responsibility for choosing parent runs and `gamma`. Verify that every field in the README exists in `user_config.py`.

## 9. Bike Sharing demo

- [x] 9.1 Implement `demo/bike_snapshots.py`: download and cache (OpenML, with the UCI CSV fallback from D13), month index, snapshot `k`, an error past the last month, and the sliding-window hook (off by default). Verify with tests: snapshot 7 holds exactly months 1-7, an out-of-range snapshot errors with the largest valid number, the sliding window of 6 months on snapshot 9 keeps months 4-9, and a second load works with network disabled.
- [x] 9.2 Write `demo/demo_config.py` (one-month validation and test windows, RMSE minimized, a small LightGBM search space, small budgets) and `demo/run_demo.py`, which runs the four sessions from the demo spec against a new SQLite store and prints the per-session summary. Verify that `uv run python demo/run_demo.py` completes on CPU, prints four summaries, and that session 1 shows "first promotion".
- [x] 9.3 Add a README section "Running the demo" with the exact commands and a sample of the expected output. Verify that the commands run as written.

## 10. End-to-end check

- [x] 10.1 Run the full test suite and the demo from a clean checkout (`uv sync && uv run pytest && uv run python demo/run_demo.py`), then open the MLflow UI and confirm the four parent runs with nested trials, a trials table on each parent, and registry versions with the `champion` alias on the latest. Verify that all three commands exit 0 and the UI shows the expected structure.
- [x] 10.2 Run `openspec validate add-hpo-template --strict` and confirm it passes.

## Workflow follow-up

- Run `openspec-verify-change` to check the code against the specs before archiving.
- Archive the change with `openspec-archive-change` once it is reviewed.
