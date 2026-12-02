# Proposal

## Why

Trial concurrency is hard-coded at 4 (`DEFAULT_MAX_CONCURRENT`). Trials request no resources from Ray, and LightGBM in each trial takes every core on the machine. So concurrent trials oversubscribe the CPU, and a session can only ever use the one machine that runs `hpo run`. Users need to say "run `n` trials at once, each on a single machine with `m` CPUs and `k` GB of memory", and have those trials spread across the machines of a Ray cluster.

## What Changes

- New settings, named after Ray's own parameters:
  - `max_concurrent_trials` (`n`): trials running at once.
  - `resources_per_trial = {"cpu": m, "memory": k_bytes}`: what each trial reserves (`m` is a whole number ≥ 1). On the CLI these are `--cpus-per-trial` and `--memory-per-trial`, which accepts sizes like `4GB` or `4GiB`.
  - `ray_address`: which Ray cluster to use. Local by default; `auto` or `host:6379` to join a cluster that this machine belongs to. `RAY_ADDRESS` is honored as usual. Ray Client (`ray://`) is rejected: run `hpo run` on a cluster node, or submit it with `ray job submit`.
- Each trial runs entirely on one node (a single resource bundle). Concurrent trials go to whichever nodes have room, so a session can use a whole cluster.
- Each trial's LightGBM thread count matches its reserved CPUs, and so does every model trained during promotion, unless `fixed_params` sets one explicitly.
- Before anything is recorded, the session checks that at least one node can fit one trial's resource request. A request no node can satisfy is rejected instead of hanging.
- The parent run records the concurrency, the per-trial resources and the cluster address. Each child run records the node it ran on.
- CPU only: GPU requests are rejected for now.
- Behavior change (not breaking): trials now default to 1 CPU, and LightGBM is limited to that many threads. Before, each trial used every core. Results stay deterministic per seed, but scores can differ slightly from earlier versions.

## Capabilities

### New Capabilities
- `trial-resources`: how many trials run at once, what each trial reserves, placing trials on one node each across a cluster, the feasibility check, and what is recorded about it.

### Modified Capabilities
<!-- None: hpo-modes ordering/pruning requirements are unchanged by concurrency. -->

## Impact

- `src/hpo_template/config.py`: new `UserConfig` fields; `DEFAULT_MAX_CONCURRENT` becomes the default for `max_concurrent_trials`.
- `src/hpo_template/cli.py`: new flags and size parsing.
- `src/hpo_template/tuning.py`: `tune.with_resources`, `num_threads` injection, concurrency wiring.
- `src/hpo_template/promotion.py` (thread setting later moved into the model adapter by `add-model-adapters`): training-length runs and refits run on the driver; they use the same `num_threads` so they train the way the trials did.
- New `src/hpo_template/cluster.py`: connecting to Ray, shipping the package to the cluster, and the feasibility check.
- `src/hpo_template/session.py`, `src/hpo_template/tracking.py`: ordering (the cluster checks run before the experiment is looked up or created) and recording.
- Overlaps with `add-artifact-storage-uris`, `add-model-adapters` and `add-holdout-and-validation-strategies` in `config.py`, `cli.py` and `session.py`. No hard dependency; recommended order is storage → resources → models (`add-model-adapters`) → holdout → classification (`add-classification`).
- Works best together with `add-artifact-storage-uris`: a multi-node cluster needs a shared trial-results `storage_path`.
- `user_config.py`, `README.md`, tests (including a simulated multi-node cluster using Ray's test utilities).
