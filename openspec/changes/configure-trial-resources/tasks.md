# Tasks

## 1. Settings and validation

- [ ] 1.1 Add `max_concurrent_trials` (default 4), `resources_per_trial` (default `{"cpu": 1}`) and `ray_address` (default None) to `UserConfig`/`from_module`, rejecting keys other than `cpu`/`memory` (GPU included), `cpu` that is not a whole number ≥ 1 (e.g. 0 or 1.5), negative memory, and concurrency below 1; verify with `tests/test_config.py` cases for each rejection and for the defaults
- [ ] 1.2 Add a size parser (`512MB`, `4GB`, `4GiB`, plain bytes; invalid strings raise) and the CLI flags `--max-concurrent-trials`, `--cpus-per-trial`, `--memory-per-trial` and `--ray-address`, overriding config key by key; verify with `tests/test_cli.py` cases including `4GiB` → 4294967296

## 2. Cluster connection and feasibility

- [ ] 2.1 Create `src/hpo_template/cluster.py` with `connect(ray_address)`: reuse an existing connection, reject `ray://` addresses (from the argument or `RAY_ADDRESS`), start local Ray when no address is set, and pass `py_modules=[hpo_template]` when an address is set (argument first, else `RAY_ADDRESS`); verify with tests (monkeypatched `ray.init`) for the reuse path, the `ray://` rejection, the `RAY_ADDRESS` fallback, and the runtime_env passed
- [ ] 2.2 Implement the feasibility check against alive nodes' totals, with an error naming the request and the largest node; verify with a unit test on fake `ray.nodes()` output and a session test that an oversized request creates no parent run
- [ ] 2.3 Call connect + feasibility in `session.run` after validation (and after the storage preflight if present), before `ensure_experiment`; verify that a rejected session leaves no experiment in the tracking store, and that the existing session tests still pass

## 3. Trial placement and threads

- [ ] 3.1 Wrap the trainable with `tune.with_resources` using a single-bundle `PlacementGroupFactory` built from `resources_per_trial`, and pass `max_concurrent_trials` to the existing limiters; verify with a tuning test (concurrency 2, budget 6) whose recorded trial start/end times never overlap more than 2
- [ ] 3.2 Inject `num_threads = cpu` into trial params and into both promotion fits (`determine_training_length` and `refit`) unless `fixed_params` sets it or an alias; verify with tests that inspect the params passed to `lgb.train` (monkeypatched) in all three places, for both cases
- [ ] 3.3 Add a `slow`-marked test using `ray.cluster_utils.Cluster` with two 2-CPU nodes, 2 CPUs per trial and concurrency 2, asserting the trials ran on two distinct nodes; verify it passes locally and in CI

## 4. Recording and docs

- [ ] 4.1 Log `max_concurrent_trials`, `cpus_per_trial`, `memory_per_trial` and `ray_address` on the parent run, and tag each child run with `hpo.node_ip` from its recorded results; verify with a tracking test reading the params and tags back
- [ ] 4.2 Set the `hpo.warning` parent tag and print a warning when more than one node is alive and the trial-results storage is local or unset; verify with a test on a faked two-node `ray.nodes()`
- [ ] 4.3 Document the settings in `user_config.py` and the README (cluster usage, same environment on every node, shared storage, the thread-count behavior change); verify the README local example runs with `--max-concurrent-trials 2 --cpus-per-trial 1`
- [ ] 4.4 Run `uv run pytest -q` and the demo; verify both pass
