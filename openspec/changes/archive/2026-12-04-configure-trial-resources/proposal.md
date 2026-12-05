# Proposal

## Why

`HPOSearchCV` already takes `max_concurrent_trials` and `resources_per_trial`, but they only work reliably on one machine, and they fail quietly:
- Ray starts implicitly inside `fit`, so a session cannot reliably join a cluster, and worker nodes are not given the package.
- A request that no node can fit leaves `fit` waiting forever, with its parent run already open.
- Any resource key is accepted, so a typo like `"cpus"` becomes a custom resource that never gets scheduled.
- Nothing records how trials were placed.

Users need to say "run `n` trials at once, each on one machine with `m` CPUs and `k` GB of memory", and have those trials spread across the machines of a Ray cluster.

## What Changes

- Three `HPOSearchCV` parameters, named as in Ray, holding plain values and validated when `fit` is called:
  - `max_concurrent_trials` (existing, default 4): unchanged.
  - `resources_per_trial` (existing): restricted to `{"cpu": m, "memory": k}`. `cpu` is a whole number ≥ 1; `memory` is a byte count or a size string such as `"4GB"` or `"4GiB"`. `None` means `{"cpu": 1}`. Any other key, including `gpu`, is rejected. **BREAKING** for callers that pass fractional CPUs or other resource keys, which Ray previously received unchanged.
  - New `ray_address` (default `None`): `"auto"` or `"host:6379"` joins a cluster that this machine belongs to. `None` falls back to `RAY_ADDRESS`, then to a new local instance. **BREAKING** (minor): today's implicit start joins a cluster started with `ray start` on this machine even with no address; with `None` and no `RAY_ADDRESS`, a session now always runs locally, and joining a cluster is explicit. Ray Client addresses (`ray://`) are rejected.
- A Ray connection that already exists in the process (a notebook, tests, or a user's own `ray.init(...)` with a custom runtime environment) is used as is, unless it is a Ray Client connection, which is rejected like a `ray://` address. If `ray_address` is also set, `fit` fails with a conflict error, unless the search itself made that connection for the same `ray_address` (a repeated `fit`). That is the escape hatch for setups the parameters do not cover.
- When the search connects to a cluster itself, it ships `hpo_template` to the workers. Other dependencies, including the user's own modules that define estimators or scorers, must be installed on every node.
- Each trial runs entirely on one node; concurrent trials go to whichever nodes have room.
- Before anything is recorded, `fit` checks that at least one live node can fit one trial's request. A request no node can satisfy is rejected instead of hanging.
- Threads: the search never changes the estimator's recorded parameters. It limits native thread pools (OpenMP, BLAS) in each trial to the trial's CPU count, so concurrent trials do not oversubscribe a node. An unset LightGBM `n_jobs` — which LightGBM itself reads as "every core", overriding thread limits — is resolved to the trial's CPU count on the trial's internal clone only. The refits in `fit` and `promote` run on the driver without a limit and use the whole machine, as today. A thread count set explicitly on the estimator takes precedence. Joblib-based `n_jobs` stays the user's setting, and the README says how to size it.
- Recording: the parent run records the concurrency, the resolved per-trial resources, and the cluster address actually connected to (read from Ray, also when an existing connection is reused); each child run records the Ray node ID it ran on (from the trial itself; `unknown` when a trial failed before reporting anything). When more than one node is alive and trial results use local storage, `fit` warns and tags the parent run.
- CPU only: GPU requests are rejected for now.

## Capabilities

### New Capabilities
- `trial-resources`: how many trials run at once, what each trial reserves, placing trials on one node each across a cluster, thread limits, choosing the cluster, the feasibility check, and what is recorded about it.

### Modified Capabilities
- `search-estimator`: the "Trial concurrency and resources" requirement moves to `trial-resources`, which specifies it fully.

## Impact

- `src/hpo_template/search.py`: the `ray_address` parameter; stricter `resources_per_trial` validation with a resolved private copy; connection and feasibility check in `fit` before the experiment is looked up or created; docstring entries.
- New `src/hpo_template/cluster.py`: connecting to Ray, shipping the package, the feasibility check, and the size parser.
- `src/hpo_template/trainable.py`: thread limits inside each trial, and the node ID added to every reported result.
- `src/hpo_template/tuning.py`: resolved resources passed to `tune.with_resources`.
- `src/hpo_template/tracking.py`: parent-run params, the `hpo.node_id`/`hpo.node_ip` child tags and the shared-storage warning tag.
- No new dependency: `threadpoolctl` already comes with scikit-learn.
- `README.md` ("Concurrency and clusters" section), tests (including a simulated two-node cluster using Ray's test utilities, in a test marked `slow`).
- `pyproject.toml`: registers the `slow` pytest marker.
- Builds on `add-artifact-storage-uris` (merged in #4): the shared-storage warning reads `storage_path`.
