# Design

## Context

- `tuning.run_tuning` caps concurrency with `ConcurrencyLimiter` (Optuna) or `BasicVariantGenerator(max_concurrent=…)` (greedy), set from `max_concurrent` (default 4). Trials are plain function trainables with no resource request, so Ray's default of 1 CPU per trial applies. LightGBM, however, uses all cores by default.
- Nothing calls `ray.init`. `Tuner.fit()` auto-starts a local Ray instance.
- Data reaches trials through `tune.with_parameters`, which stores it in Ray's object store, so remote nodes can read it. The trainable lives in `hpo_template.trainable`, so worker nodes must be able to import `hpo_template`.
- All MLflow logging happens on the driver: the `MLflowLoggerCallback` and the `TrialRecorder` are driver-side callbacks. Workers never talk to the tracking store.
- Ray adds `node_ip` and `hostname` to every reported trial result.

## Goals / Non-Goals

**Goals:**
- Settings named the way Ray names them.
- A trial never spans nodes. Trials use whichever nodes have room.
- No CPU oversubscription by default.

**Non-Goals:**
- Distributed training within one trial (Ray Train `ScalingConfig`).
- GPUs or custom resources.
- Driving an autoscaler: the feasibility check sees only live nodes.
- Strict even spreading across nodes. Ray's default scheduler decides placement among nodes with capacity.
- Installing dependencies on worker nodes. Workers must already have the same environment (image, venv).
- Ray Client (`ray://`). With Ray Client, the Tune driver and its callbacks (MLflow logging, the trial recorder) would need the tracking store and data loader reachable from wherever the driver runs, which this template does not arrange. Run `hpo run` on a cluster node, or submit it with `ray job submit`.

## Decisions

**D1. Setting names follow Ray.**
- User config: `max_concurrent_trials: int = 4`, `resources_per_trial: dict = {"cpu": 1}` (keys `cpu`, a whole number ≥ 1, and `memory` in bytes, exactly what `tune.with_resources` accepts), and `ray_address: str | None = None`.
- CLI: `--max-concurrent-trials`, `--cpus-per-trial`, `--memory-per-trial` (parses `512MB`, `4GB`, `4GiB` or plain bytes; SI and IEC suffixes are both accepted and kept distinct), and `--ray-address`. CLI values override the config key by key.
- Any key other than `cpu`/`memory`, or a `gpu` key, is rejected in `UserConfig.from_module`.
- Alternative considered: `n_workers`/`cores`/`gb`. These are not Ray terms, and "workers" means something else in Ray Train.

**D2. Single-bundle placement.** The trainable is wrapped with `tune.with_resources(trainable, PlacementGroupFactory([{"CPU": cpu, "memory": mem}]))`. A single bundle is always placed on one node, which guarantees one node per trial. Spreading across trials comes from Ray scheduling each trial's placement group independently on any node with capacity.
- Alternative considered: `strategy="STRICT_SPREAD"`. It applies within one placement group, between its bundles, not across trials, so it does nothing for single-bundle trials.

**D3. Concurrency stays on the searcher-level limiters**, not `TuneConfig.max_concurrent_trials`. We keep the existing limiters, because Optuna's `constant_liar` and the startup-proposal ordering (hpo-modes) rely on the limiter wrapping the searcher. `max_concurrent_trials` simply replaces `max_concurrent` as the value passed in. The `session.run(max_concurrent=…)` keyword stays as an alias for tests.

**D4. Thread count.** `num_threads = cpu` is injected into the trainable's params and into the params of every promotion fit: `determine_training_length`'s early-stopped run and `refit`. This is skipped if `fixed_params` contains `num_threads` or any LightGBM alias (`num_thread`, `nthread`, `nthreads`, `n_jobs`). Promotion fits run on the driver with the same thread count, so challenger and champion are trained the way their trials were. This injection is LightGBM-specific on purpose: `add-model-adapters` moves it into the adapter's thread hook (`num_threads` for LightGBM, `n_jobs` for scikit-learn), keeping the behavior the spec requires.

**D5. Cluster connection (`cluster.connect`).** If `ray.is_initialized()` is already true (tests, notebooks), the existing connection is reused. Otherwise:
- **A `ray://` address** (from config, CLI or `RAY_ADDRESS`) is rejected with the error from the spec.
- **No `ray_address` and no `RAY_ADDRESS` set:** `ray.init()` starts a local cluster.
- **An address is set** (config/CLI, else `RAY_ADDRESS`): `ray.init(address=…, runtime_env={"py_modules": [<hpo_template package dir>]})` ships our package to the workers. Third-party dependencies must already be installed on the workers. The existing `.rayignore` keeps uploads small if `working_dir` is ever used.

The connection and the feasibility check (D6) run in `session.run` after `settings.validate()` and the storage preflight, and before `ensure_experiment`, so a rejected session leaves no experiment behind.

**D6. Feasibility check.** `ray.nodes()` is filtered to alive nodes. The check passes if any node's total `CPU` is at least `cpu` and its `memory` is at least `mem`. Otherwise it raises, naming the request and the largest node's capacity. Only node totals are checked, not current availability: a busy node will free up, but a node that is too small never will.

**D7. Recording.**
- Parent run params: `max_concurrent_trials`, `cpus_per_trial`, `memory_per_trial` (bytes; `null` when unset), and `ray_address` (`local` when local).
- `tracking.tag_child_runs` adds the tag `hpo.node_ip`, taken from the trial's recorded results.

**D8. Shared-storage warning.** When more than one alive node exists and the trial-results `storage_path` (from `add-artifact-storage-uris`) is unset or a local path, the session sets the tag `hpo.warning` on the parent run and prints a warning. It does not fail: the local path may be an NFS mount on every node. If the storage change has not landed yet, the check treats the storage path as unset.

## Risks / Trade-offs

- [LightGBM scores can shift with thread count] → Documented as a behavior change. Within one session, trials and refits share a thread count, so comparisons stay fair.
- [Infeasible check misses autoscaling clusters] → Non-goal. Documented: start nodes first, or reduce the request.
- [Worker environment drift: a different lightgbm version on a node] → Documented requirement to run the same image or venv on every node. Out of scope to enforce.
- [Multi-node tests are slow or flaky] → Use `ray.cluster_utils.Cluster` with two small simulated nodes in one test marked `slow` and still run in CI. Keep the other tests on the local instance.
- [Concurrency > 1 changes which trials ASHA prunes] → This is already true today at 4. The hpo-modes ordering guarantees hold by proposal order (existing `_StartupTPESampler`).
