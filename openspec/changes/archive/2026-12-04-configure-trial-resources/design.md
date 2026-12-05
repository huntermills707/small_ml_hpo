# Design

## Context

- `HPOSearchCV._validate_parameters` requires `max_concurrent_trials >= 1` and accepts any `resources_per_trial` dict whose values are positive numbers. `tuning.run_tuning` wraps the trainable with `tune.with_resources(trainable, resources_per_trial)`, which Ray turns into a single-bundle placement group, and caps concurrency with `ConcurrencyLimiter` (Optuna) or the greedy limiter.
- Nothing calls `ray.init`. `Tuner.fit()` starts Ray implicitly, which behaves like `ray.init()` with no address: it honors `RAY_ADDRESS`, and otherwise joins the cluster most recently started with `ray start` on this machine (recorded under `/tmp/ray/ray_current_cluster`), if any, before falling back to a new local instance (Ray 2.60 `services.get_ray_address_from_environment`). It ships nothing to workers, so on a cluster node a session can silently spread over the whole cluster without the package.
- Ray sets `OMP_NUM_THREADS` in each trial to its CPU reservation: checked on Ray 2.60.1, a trial sees `1` by default and `2` with `{"cpu": 2}`, while the driver has it unset. That covers OpenMP code that uses the default thread count, but not LightGBM's scikit-learn API: it resolves an unset `n_jobs` to the machine's physical cores and passes it as an explicit `num_threads` on every fit, which overrides both `OMP_NUM_THREADS` and `threadpool_limits` (D6 handles this).
- The `best_estimator_` refit (in `fit`) and the training-length runs and refits in `promote` run on the driver, with no thread limit.
- Data reaches trials through `tune.with_parameters`, which stores it in Ray's object store, so remote nodes can read it. The estimator is pickled with cloudpickle: classes defined in `__main__` travel by value, classes from importable modules by reference, so those modules must be importable on the workers.
- All MLflow logging happens on the driver: the `MLflowLoggerCallback` and the `TrialRecorder` are driver-side callbacks. Ray adds `node_ip` and `hostname` to every reported trial result, but not a node ID. On the driver, a trial's location (`Trial.temporary_state.location`) is likewise only an IP and is filled from results. Nodes simulated by `ray.cluster_utils.Cluster` on one host share an IP, and so may real nodes behind NAT or in containers, so an IP does not identify a node. A trial that fails before its first report (e.g. `set_params` raising in `trainable.run_trial`, outside the fit error handling) leaves no result, and `TrialRecorder.on_trial_error` records only that it failed.

## Goals / Non-Goals

**Goals:**
- Flat, scikit-learn-style parameters named the way Ray names them.
- A trial never spans nodes. Trials use whichever nodes have room.
- No CPU oversubscription from native thread pools in trials, without touching estimator parameters.

**Non-Goals:**
- Distributed training within one trial (Ray Train `ScalingConfig`).
- GPUs or custom resources.
- Driving an autoscaler: the feasibility check sees only live nodes.
- Strict even spreading across nodes. Ray's default scheduler decides placement among nodes with capacity.
- Installing dependencies on worker nodes. Workers must already have the same environment (image, venv), including the user's own modules.
- A `runtime_env` (or other `ray.init`) parameter. Users who need one call `ray.init(...)` themselves before `fit` (D4).
- Managing Ray's lifecycle: the search never shuts Ray down, as today.
- Ray Client (`ray://`). With Ray Client, the Tune driver and its callbacks would need the tracking store and data reachable from wherever the driver runs, which this template does not arrange. Run the script on a cluster node, or submit it with `ray job submit`.

## Decisions

**D1. Flat parameters named as in Ray.** `HPOSearchCV(..., max_concurrent_trials=4, resources_per_trial=None, ray_address=None)`:
- `resources_per_trial` keeps the dict form of `tune.with_resources`, restricted to the keys `cpu` (an `int` ≥ 1; `bool` and floats are rejected) and `memory` (an `int` ≥ 0 in bytes, or a size string: `512MB`, `4GB`, `4GiB`; SI and IEC suffixes are both accepted and kept distinct). Any other key is rejected, naming it; a `gpu` key gets the "CPU only" error.
- `_validate_parameters` resolves it into a private `{"cpu": int, "memory": int}` and never mutates the parameter, so `get_params()` still returns what the user passed.
- `ray_address` is `None` or a non-empty string; an empty string and a `ray://` value are rejected in `_validate_parameters`.
- Alternative considered: scikit-learn's `n_jobs`. In scikit-learn it means joblib workers on one machine, which is not what a per-trial reservation on a cluster is.
- Alternative considered: separate `cpus_per_trial`/`memory_per_trial` parameters. `resources_per_trial` already shipped with the API and matches Ray's own name and shape.
- Alternative considered: a `ResourceConfig` object. Scikit-learn parameters are plain values.

**D2. Single-bundle placement** (as today). `tune.with_resources(trainable, {"cpu": cpu, "memory": mem})` gives each trial one bundle, which is always placed on one node. Spreading across trials comes from Ray scheduling each trial's placement group independently on any node with capacity.
- Alternative considered: `strategy="STRICT_SPREAD"`. It applies between the bundles of one placement group, not across trials, so it does nothing for single-bundle trials.

**D3. Concurrency stays on the searcher-level limiters** (as today), not `TuneConfig.max_concurrent_trials`. Optuna's `constant_liar` and the startup-proposal ordering (hpo-modes) rely on the limiter wrapping the searcher.

**D4. Cluster connection (`cluster.connect(ray_address)`)**, called from `fit` after parameter validation (including the storage checks, `cv`, scoring and distribution checks, so those fail without starting Ray) and before `ensure_experiment`, so a rejected `fit` leaves no experiment behind:
- **Ray already initialized in this process:** if it is a Ray Client connection (`ray.util.client.ray.is_connected()`; `ray.is_initialized()` is also true then), reject it with the same error as a `ray://` address, before anything is recorded. Otherwise, with `ray_address=None`, use that connection as is; `RAY_ADDRESS` is not consulted. With `ray_address` set, reuse it only if `connect` itself made that connection for the same `ray_address` (repeated notebook fits); any other existing connection raises a conflict error before anything is recorded, telling the user to pass `ray_address=None` or call `ray.shutdown()`. `connect` remembers its own (argument, GCS address) pair rather than comparing address strings, since `auto` or `host:6379` can't be reliably matched against the connected GCS address. A warning was considered and rejected: warning filters can hide it, and trials would run on a cluster the caller didn't ask for. This keeps repeated `fit` calls in a notebook working, and lets users pass their own `runtime_env`, namespace or logging options through `ray.init(...)`.
- **Otherwise the address is `ray_address`, else `RAY_ADDRESS`.** A `ray://` address from the environment is rejected the same way as one from the parameter. `ray.init` itself replaces `"auto"` with `RAY_ADDRESS` when that is set, so `connect` resolves `"auto"` the same way before checking for `ray://`.
- **No address:** `ray.init(address="local")` always starts a new local instance. Plain `ray.init()` would instead join a `ray start` cluster on this machine without shipping the package; joining a cluster is now always explicit (`ray_address="auto"`, an address, or `RAY_ADDRESS`).
- **An address:** `ray.init(address=…, runtime_env={"py_modules": [<hpo_template package dir>]})` ships our package to the workers. Third-party dependencies and the user's own modules must already be installed on the workers.
- Alternative considered: keep Ray's auto-join when no address is set, and ship `py_modules` on every `ray.init` the search makes. It keeps today's implicit behavior, but whether a session runs on one machine or a whole cluster would depend on whether `ray start` was ever run on the machine, which is easy to miss.

`cluster.connect` returns the address actually connected to, read from Ray after connecting (`ray.get_runtime_context().gcs_address`), on every path including reuse, for recording (D7).

**D5. Feasibility check.** `ray.nodes()` is filtered to alive nodes. The check passes if any node's total `CPU` is at least `cpu` and its `memory` is at least `mem`. Otherwise it raises, naming the request and the most CPUs and the most memory found on any alive node, reported separately (the node with the most CPUs need not have the most memory). Only node totals are checked, not current availability: a busy node will free up, but a node that is too small never will.

**D6. Thread limits in trials only.** `threadpoolctl.threadpool_limits(limits=cpu)` wraps the fit inside each trial (`trainable.run_trial`). Ray's `OMP_NUM_THREADS` covers OpenMP code that uses the default thread count; the explicit limit also covers BLAS builds that do not read it, and makes the guarantee independent of Ray's default.

One carve-out is needed for LightGBM's scikit-learn API: it resolves an unset `n_jobs` to the machine's physical cores and passes it as an explicit `num_threads` on every fit, overriding both mechanisms above. The trial clone therefore resolves an unset LightGBM `n_jobs` to the trial's CPU count (`trainable._resolve_trial_thread_settings`). LightGBM estimators are recognized by `isinstance(…, lightgbm.LGBMModel)`, with LightGBM's private `_process_n_jobs` hook only as a fallback, so a LightGBM rename can't silently disable the resolution. Only unset values are resolved, only on the trial's internal clone: an explicit setting always wins, non-LightGBM `n_jobs` parameters keep their joblib meaning (`None` already means one worker there), the recorded config never contains the resolved value, and `best_estimator_` keeps `n_jobs=None`.

The `best_estimator_` refit in `fit` and the training-length runs and refits in `promote` run on the driver without a limit, as today. They train one model at a time on the whole training set, so using every core makes them faster, and the extra data affects their scores far more than the thread count does.

A model that sets its own thread count explicitly (for example LightGBM's `num_threads > 0`, which LightGBM applies on each call) takes precedence naturally. Joblib `n_jobs` is not a native thread pool and is not limited; the README recommends `n_jobs` ≤ the trial's CPUs.
- Alternative considered: injecting `num_threads`/`n_jobs` into the estimator's parameters (the earlier plan). It breaks the search's promise never to change the estimator's parameters, the registered config would differ from the searched one, and it is library-specific.
- Alternative considered: also limit the driver refits to the trial CPU count, so they train exactly the way their trials did. Rejected: refits would be much slower on large machines (1 thread by default) for a difference in scores that is small next to the effect of training on more data.
- Alternative considered: rely on Ray's `OMP_NUM_THREADS` only. It misses BLAS builds that ignore it.
- Alternative considered: set the environment variables on the driver. They are process-wide and have no effect once the native libraries are loaded.

**D7. Recording.**
- `ParentRunInfo` gains, and `open_parent` logs, the params `max_concurrent_trials`, `resources_per_trial` (the resolved dict as canonical JSON, memory in bytes, `0` when unset) and `ray_address` (the address `cluster.connect` returned, i.e. the GCS address actually connected to, whether the instance is local, joined, or reused; never a label such as `local`).
- Node identity comes from the trainable, not the driver: `run_trial` reads `ray.get_runtime_context().get_node_id()` as its first statement and adds it as `node_id` to every result it reports (including failure results reported under `error_score`). `tracking.tag_child_runs` sets `hpo.node_id` from the recorded results, and `hpo.node_ip` alongside it for readability.
- A trial with no recorded result (it failed before its first report, e.g. `set_params` raised or `error_score="raise"`) gets `hpo.node_id=unknown`, so every child run carries the tag. Moving `set_params` into the error handling to report such failures would change how they interact with `error_score`, which is out of scope.
- Alternative considered: capturing placement on the driver at trial start. The driver only learns an IP, and only from results, through Tune internals.

**D8. Shared-storage warning.** When more than one alive node exists and `storage_path` (from `add-artifact-storage-uris`) is unset or uses the built-in local backend (a plain path or `file:`), `fit` emits a `UserWarning` and sets the tag `hpo.warning` on the parent run. It does not fail: the local path may be an NFS mount on every node.

## Risks / Trade-offs

- [Refits use more threads than their trials, so a thread-sensitive model such as LightGBM can score slightly differently from the same config in a trial] → Accepted. The refit trains on more data than any trial, which dominates the difference. Champion and challenger are both refit on the driver the same way, so the promotion comparison stays fair.
- [Callers passing fractional CPUs or other keys break] → Marked BREAKING in the proposal; the error names the offending key or value.
- [An existing Ray connection conflicts with `ray_address`] → `fit` fails with a conflict error unless the search made that connection for the same `ray_address`; with `ray_address=None` the existing connection is reused, and the parent run records the address actually used. An existing Ray Client connection is rejected rather than reused (D4).
- [Trials that fail before reporting have no known node] → Tagged `unknown`; such failures happen before any training, so their placement does not matter for oversubscription.
- [On a machine where `ray start` was run, a session with no address no longer joins that cluster as today's implicit start does] → Intended, and marked in the proposal. The README says to pass `ray_address="auto"` or set `RAY_ADDRESS` to use the cluster.
- [Infeasible check misses autoscaling clusters] → Non-goal. Documented: start nodes first, or reduce the request.
- [User modules or package versions missing on a worker] → The trial fails and follows `error_score`. Documented requirement to run the same image or venv on every node, with the user's modules installed.
- [Multi-node tests are slow or flaky] → Use `ray.cluster_utils.Cluster` with two small simulated nodes in one test marked `slow`, asserting on distinct `node_id` values (the simulated nodes share an IP), (registered under `[tool.pytest.ini_options] markers` in `pyproject.toml`) and still run in CI, which runs plain `pytest -q`. Keep the other tests on the local instance.
- [Concurrency > 1 changes which trials ASHA prunes] → Already true at the default of 4. The hpo-modes ordering guarantees hold by proposal order.

## Migration Plan

Callers passing keys other than `cpu`/`memory`, or fractional CPUs, in `resources_per_trial` change them to whole CPUs. Users who relied on a session implicitly joining a `ray start` cluster on the same machine pass `ray_address="auto"` or set `RAY_ADDRESS`. Everything else is additive. Rollback: revert the change.
