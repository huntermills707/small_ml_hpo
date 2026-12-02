# Design

## Context

- `HPOSearchCV._validate_parameters` requires `max_concurrent_trials >= 1` and accepts any `resources_per_trial` dict whose values are positive numbers. `tuning.run_tuning` wraps the trainable with `tune.with_resources(trainable, resources_per_trial)`, which Ray turns into a single-bundle placement group, and caps concurrency with `ConcurrencyLimiter` (Optuna) or the greedy limiter.
- Nothing calls `ray.init`. `Tuner.fit()` starts Ray implicitly; that honors `RAY_ADDRESS` and an already-running local cluster, but ships nothing to workers.
- Ray sets `OMP_NUM_THREADS` in each trial to its CPU reservation: checked on Ray 2.60.1, a trial sees `1` by default and `2` with `{"cpu": 2}`, while the driver has it unset. OpenMP models such as LightGBM therefore already stay within their reservation in trials.
- The `best_estimator_` refit (in `fit`) and the training-length runs and refits in `promote` run on the driver, with no thread limit.
- Data reaches trials through `tune.with_parameters`, which stores it in Ray's object store, so remote nodes can read it. The estimator is pickled with cloudpickle: classes defined in `__main__` travel by value, classes from importable modules by reference, so those modules must be importable on the workers.
- All MLflow logging happens on the driver: the `MLflowLoggerCallback` and the `TrialRecorder` are driver-side callbacks. Ray adds `node_ip` and `hostname` to every reported trial result.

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
- `ray_address` is `None` or a string; a `ray://` value is rejected in `_validate_parameters`.
- Alternative considered: scikit-learn's `n_jobs`. In scikit-learn it means joblib workers on one machine, which is not what a per-trial reservation on a cluster is.
- Alternative considered: separate `cpus_per_trial`/`memory_per_trial` parameters. `resources_per_trial` already shipped with the API and matches Ray's own name and shape.
- Alternative considered: a `ResourceConfig` object. Scikit-learn parameters are plain values.

**D2. Single-bundle placement** (as today). `tune.with_resources(trainable, {"cpu": cpu, "memory": mem})` gives each trial one bundle, which is always placed on one node. Spreading across trials comes from Ray scheduling each trial's placement group independently on any node with capacity.
- Alternative considered: `strategy="STRICT_SPREAD"`. It applies between the bundles of one placement group, not across trials, so it does nothing for single-bundle trials.

**D3. Concurrency stays on the searcher-level limiters** (as today), not `TuneConfig.max_concurrent_trials`. Optuna's `constant_liar` and the startup-proposal ordering (hpo-modes) rely on the limiter wrapping the searcher.

**D4. Cluster connection (`cluster.connect(ray_address)`)**, called from `fit` after parameter validation (including the storage checks) and before `ensure_experiment`, so a rejected `fit` leaves no experiment behind:
- **Ray already initialized in this process:** use that connection as is; `ray_address` and `RAY_ADDRESS` are not consulted. This keeps repeated `fit` calls in a notebook working, and lets users pass their own `runtime_env`, namespace or logging options through `ray.init(...)`.
- **Otherwise the address is `ray_address`, else `RAY_ADDRESS`.** A `ray://` address from the environment is rejected the same way as one from the parameter.
- **No address:** `ray.init()` starts a local instance (today's behavior, made explicit).
- **An address:** `ray.init(address=…, runtime_env={"py_modules": [<hpo_template package dir>]})` ships our package to the workers. Third-party dependencies and the user's own modules must already be installed on the workers.

**D5. Feasibility check.** `ray.nodes()` is filtered to alive nodes. The check passes if any node's total `CPU` is at least `cpu` and its `memory` is at least `mem`. Otherwise it raises, naming the request and the largest node's capacity. Only node totals are checked, not current availability: a busy node will free up, but a node that is too small never will.

**D6. Thread limits in trials only, without touching estimator parameters.** `threadpoolctl.threadpool_limits(limits=cpu)` wraps the fit inside each trial (`trainable.run_trial`). Ray's `OMP_NUM_THREADS` already covers OpenMP models; the explicit limit also covers BLAS builds that do not read it, and makes the guarantee independent of Ray's default.

The `best_estimator_` refit in `fit` and the training-length runs and refits in `promote` run on the driver without a limit, as today. They train one model at a time on the whole training set, so using every core makes them faster, and the extra data affects their scores far more than the thread count does.

A model that sets its own thread count explicitly (for example LightGBM's `num_threads > 0`, which LightGBM applies on each call) takes precedence naturally. Joblib `n_jobs` is not a native thread pool and is not limited; the README recommends `n_jobs` ≤ the trial's CPUs.
- Alternative considered: injecting `num_threads`/`n_jobs` into the estimator's parameters (the earlier plan). It breaks the search's promise never to change the estimator's parameters, the registered config would differ from the searched one, and it is library-specific.
- Alternative considered: also limit the driver refits to the trial CPU count, so they train exactly the way their trials did. Rejected: refits would be much slower on large machines (1 thread by default) for a difference in scores that is small next to the effect of training on more data.
- Alternative considered: rely on Ray's `OMP_NUM_THREADS` only. It misses BLAS builds that ignore it.
- Alternative considered: set the environment variables on the driver. They are process-wide and have no effect once the native libraries are loaded.

**D7. Recording.**
- `ParentRunInfo` gains, and `open_parent` logs, the params `max_concurrent_trials`, `resources_per_trial` (the resolved dict as canonical JSON, memory in bytes, `0` when unset) and `ray_address` (`local` for a local instance, otherwise the connected cluster's address).
- `tracking.tag_child_runs` adds the tag `hpo.node_ip`, taken from the trial's recorded results.

**D8. Shared-storage warning.** When more than one alive node exists and `storage_path` (from `add-artifact-storage-uris`) is unset or local, `fit` emits a `UserWarning` and sets the tag `hpo.warning` on the parent run. It does not fail: the local path may be an NFS mount on every node.

## Risks / Trade-offs

- [Refits use more threads than their trials, so a thread-sensitive model such as LightGBM can score slightly differently from the same config in a trial] → Accepted. The refit trains on more data than any trial, which dominates the difference. Champion and challenger are both refit on the driver the same way, so the promotion comparison stays fair.
- [Callers passing fractional CPUs or other keys break] → Marked BREAKING in the proposal; the error names the offending key or value.
- [An existing Ray connection silently wins over `ray_address`] → Documented; the parent run records the address actually used.
- [Infeasible check misses autoscaling clusters] → Non-goal. Documented: start nodes first, or reduce the request.
- [User modules or package versions missing on a worker] → The trial fails and follows `error_score`. Documented requirement to run the same image or venv on every node, with the user's modules installed.
- [Multi-node tests are slow or flaky] → Use `ray.cluster_utils.Cluster` with two small simulated nodes in one test marked `slow` and still run in CI. Keep the other tests on the local instance.
- [Concurrency > 1 changes which trials ASHA prunes] → Already true at the default of 4. The hpo-modes ordering guarantees hold by proposal order.

## Migration Plan

Callers passing keys other than `cpu`/`memory`, or fractional CPUs, in `resources_per_trial` change them to whole CPUs. Everything else is additive. Rollback: revert the change.
