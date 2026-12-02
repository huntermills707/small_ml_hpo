# Tasks

## 1. Parameters and validation

- [ ] 1.1 Add a size parser to a new `src/hpo_template/cluster.py` (`512MB`, `4GB`, `4GiB`, plain integers; invalid strings raise naming the value); verify with unit tests including `4GiB` → 4294967296, `4GB` → 4000000000 and `"4 gigs"` raising
- [ ] 1.2 Tighten `resources_per_trial` validation in `_validate_parameters` (keys `cpu`/`memory` only, the CPU-only error for `gpu`, `cpu` an `int` ≥ 1 with `bool` rejected, memory an `int` ≥ 0 or a size string) and resolve it into a private dict (default `{"cpu": 1}`) without mutating the parameter; verify with `tests/test_search.py` cases for each rejection (no experiment created) and that `get_params()["resources_per_trial"]` is unchanged after fitting with `{"cpu": 1, "memory": "1GiB"}`
- [ ] 1.3 Add `ray_address` (`str | None`, default `None`) to `HPOSearchCV.__init__` with a docstring entry, rejecting `ray://` in `_validate_parameters`; verify with tests that `clone` preserves it and that `ray_address="ray://head:10001"` fails before anything is recorded

## 2. Cluster connection and feasibility

- [ ] 2.1 Implement `cluster.connect(ray_address)`: reuse an existing connection, else the parameter, else `RAY_ADDRESS` (rejecting `ray://` from the environment), local `ray.init()` when no address is set, and `py_modules=[hpo_template]` only when connecting to an address; verify with tests (monkeypatched `ray.init`/`ray.is_initialized`) for the reuse path, parameter-over-environment precedence, the `RAY_ADDRESS` fallback and its `ray://` rejection, and the `runtime_env` passed
- [ ] 2.2 Implement the feasibility check against alive nodes' totals, with an error naming the request and the largest node; verify with a unit test on fake `ray.nodes()` output and a search test that `resources_per_trial={"cpu": 10_000}` fails promptly with no parent run created
- [ ] 2.3 Call connect + feasibility in `fit` after `_validate_parameters` (including the storage checks) and before `ensure_experiment`; verify that a rejected `fit` leaves no experiment in the tracking store, and that the existing search tests still pass

## 3. Placement and threads

- [ ] 3.1 Pass the resolved resources to `tune.with_resources` in `tuning.run_tuning` (always, so the default reserves 1 CPU explicitly); verify with the existing concurrency test (concurrency 2, 6 trials, overlap never above 2) and a tuning test that a trial's reservation equals the resolved dict
- [ ] 3.2 Wrap the trial fit in `trainable.run_trial` with `threadpool_limits(limits=cpu)`, leaving the `best_estimator_` refit and the `promote` fits unlimited; verify with a probe estimator that records the OpenMP thread limit seen in `fit` (via `threadpoolctl.threadpool_info()`): 2 in trials under `{"cpu": 2}`, and the driver's unlimited value in the best-estimator and promotion refits; and that `best_estimator_.get_params()` contains no injected thread setting
- [ ] 3.3 Add a `slow`-marked test using `ray.cluster_utils.Cluster` with two 2-CPU nodes, `resources_per_trial={"cpu": 2}` and `max_concurrent_trials=2`, asserting the trials ran on two distinct nodes; verify it passes locally and in CI

## 4. Recording and docs

- [ ] 4.1 Add `max_concurrent_trials`, the resolved `resources_per_trial` (canonical JSON) and `ray_address` (`local` or the connected address) to `ParentRunInfo` and log them in `open_parent`, and tag each child run with `hpo.node_ip` from its recorded results in `tag_child_runs`; verify with a tracking test reading the params and tags back
- [ ] 4.2 Emit a `UserWarning` and set the `hpo.warning` parent tag when more than one node is alive and `storage_path` is unset or local; verify with a test on a faked two-node `ray.nodes()` using `pytest.warns`
- [ ] 4.3 Add a README "Concurrency and clusters" section: the three parameters, the local example, joining a cluster (`ray start` on each node, then `ray_address="auto"` or `ray job submit`), calling `ray.init(...)` yourself for custom options, the same environment and user modules on every node, shared `storage_path` and `tracking_uri`, sizing `n_jobs`, and that refits use the whole driver machine; verify with a test running the README local example with `max_concurrent_trials=2, resources_per_trial={"cpu": 1}`
- [ ] 4.4 Run `uv run pytest -q` and the demo; verify both pass
