# Proposal

## Why

Small tabular models are cheap enough to retrain from scratch whenever data is refreshed, but a full hyperparameter search on every refresh wastes compute and throws away what earlier searches learned. Teams need a reusable template that carries good *configurations* (not model weights) forward across data refreshes, keeps scores honest when the data changes underneath them, and only promotes a new model when it actually beats the current one on today's data.

## What Changes

- Add a template HPO pipeline built on Ray Tune, Optuna and MLflow, using LightGBM on tabular data. Models and data are small enough that no sharding or distributed training is needed.
- Add three run modes that are presets over one pipeline, parameterized by seed count `n`, random-trial count `m`, and trial budget:
  - **fresh**: a new search with `m` random trials, then guided search.
  - **warm**: a new search seeded with the best `n` configs from previous runs, re-evaluated on the current data, then `m` random trials, then guided search.
  - **greedy**: retrain only the best `n` configs on the current data, with no search and no pruning.
- Treat each data refresh as a full snapshot, with an optional user preprocessing hook (for example, dropping old rows). Identify each snapshot by a content-derived data version, so scores are only compared within one data version.
- Select warm and greedy seeds from user-specified previous parent runs. Rank configs within each run, discount older runs by a user-set factor, merge, de-duplicate and keep the top `n`.
- Check seeds against the current search space. Drop seeds that fall outside it. When hyperparameters are added or removed, either force a fresh run or fill added hyperparameters from declared defaults, depending on a configurable policy.
- Prune poor trials with ASHA using LightGBM's per-round validation metric. Greedy mode does not prune.
- Add champion/challenger promotion: refit both the current champion's config and the best new config on the current snapshot, score both on a held-out test set the search never saw, and register the winner as a new model version. A retained champion still gets a freshly refit version.
- Record every session in MLflow: a parent run per session (mode, data version, seed sources, search-space fingerprint) with nested runs per trial, plus a per-session trials table that later warm runs read.
- Add a demo built on the Bike Sharing (hourly) dataset, cut into monthly snapshots, with a script that runs fresh, warm and greedy sessions in sequence and shows promotion outcomes.

Not in scope for this change:
- Reusing old scores when the data version is unchanged (they are always re-evaluated).
- Automatic migration of seeds across renamed or retyped hyperparameters.
- Handling feature-schema changes between snapshots beyond recording them.
- Serving or deploying the registered model.
- Distributed or multi-node execution.

## Capabilities

### New Capabilities
- `data-versioning`: loading a full data snapshot, applying the optional preprocessing hook, splitting it into train, validation and test sets by time, and deriving a content-based data version for the result.
- `hpo-modes`: the fresh, warm and greedy run modes, their seed, random-trial and budget parameters, a new Optuna study per session, and which modes use pruning.
- `seed-selection`: choosing seed configs from user-specified parent runs, with within-run ranking, the age discount factor, de-duplication and the top-`n` cut.
- `search-space-compatibility`: fingerprinting the search space, filtering seeds that fall outside it, and the force-fresh or declared-defaults policy for added and removed hyperparameters.
- `model-promotion`: refitting the champion and challenger on the current snapshot, comparing them on the test set with a configurable margin and metric direction, and registering the outcome in the MLflow Model Registry.
- `experiment-tracking`: the MLflow layout for sessions and trials, the tags each run carries, and the per-session trials table used for seeding.
- `demo-snapshots`: simulating monthly full snapshots from the Bike Sharing dataset and the demo script that walks through the three modes and promotion.

### Modified Capabilities
None. The project has no existing specs.

## Impact

- **New code**: a Python package for the pipeline plus a demo script. The project currently has no code.
- **Dependencies**: Ray Tune, Optuna, MLflow, LightGBM, pandas and scikit-learn (for fetching the dataset from OpenML).
- **Systems**: an MLflow tracking store and Model Registry. A local file or SQLite backend is enough for the demo.
- **Network**: the first demo run downloads the Bike Sharing dataset from OpenML; later runs use the local cache.
- **Users of the template**: must supply their own snapshot loader, optional preprocessing hook, search space and metric. Warm and greedy runs depend on the user choosing sensible parent runs and a discount factor.
