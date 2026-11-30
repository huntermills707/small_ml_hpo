# Design

## Context

The project is empty apart from OpenSpec. There is no code, no Python environment, and none of the libraries are installed. The machine has `uv` and a system Python 3.14. See proposal.md for the motivation and the specs for the required behavior. This document covers only how the template is built.

Constraints that shape the approach:
- A single machine with CPUs only. Ray runs locally, with one process per trial and no sharding.
- Models are LightGBM on tabular data and are always retrained from scratch, so only configs carry over between sessions.
- The template is meant to be copied and edited, so the places users customize must be few and obvious.

## Goals / Non-Goals

**Goals:**
- One session pipeline whose behavior is fully determined by mode, `n`, `m`, budget, parent IDs and `gamma`.
- Every library-specific call (Ray Tune, Optuna, MLflow, LightGBM) confined to one module each, so version changes stay local.
- Pure functions for data versioning, seed ranking and search-space checks, testable without Ray or MLflow running.

**Non-Goals:**
- A plugin system for model libraries other than LightGBM.
- A long-running service or scheduler. Sessions are started by hand or by an external pipeline.
- A remote MLflow server setup. The template works with any tracking URI but documents only local SQLite.

## Decisions

### D1. Layout: a package plus one user module

```
pyproject.toml                  uv-managed; Python pinned (see D12)
src/hpo_template/
  config.py        dataclasses for session settings; loads the user module
  space.py         search-space definition, fingerprint, compatibility check, Ray Tune conversion
  data.py          snapshot -> hook -> temporal split -> data version
  seeds.py         percentile ranking, gamma discount, de-duplication, top-n
  trainable.py     LightGBM trial function + per-round reporting callback
  tuning.py        builds the Ray Tune Tuner for each mode (searcher, scheduler)
  tracking.py      MLflow parent/child runs, trials table, reading parent sessions
  promotion.py     refit, test comparison, registry versions and alias
  session.py       orchestrates one session end to end
  cli.py           `hpo run --mode warm --parents ID [ID ...] --gamma 0.8 ...`
user_config.py                  THE file users edit: loader, hook, search space,
                                fixed LightGBM params, metric, columns, windows
demo/
  bike_snapshots.py             loader for monthly snapshots + sliding-window hook
  demo_config.py                demo's version of user_config.py
  run_demo.py                   the four-session walkthrough
tests/
```

**Why:** a template is used by copying it and editing it. A single `user_config.py` holding plain Python objects (a loader function, a hook function, a list of hyperparameters) is easier to edit than a YAML schema plus import strings, and the demo shows the same pattern in `demo_config.py`. Alternative considered: a YAML config with dotted import paths. It's more declarative, but adds a schema layer and indirection for little gain in a template.

### D2. Our own search-space definition, converted for Ray Tune

`space.py` defines `Param(name, kind, low, high, choices, default)` with kinds `float`, `logfloat`, `int` and `categorical`. It provides:
- `to_tune(space)` converts the definition to `tune.uniform`, `tune.loguniform`, `tune.randint` (upper bound adjusted, since Ray's `randint` excludes it) or `tune.choice`. `OptunaSearch` accepts this Ray Tune format.
- `contains(space, config)` checks whether a config's values fall within the bounds and choices.
- `fingerprint(space)` is SHA-256 of canonical JSON (params sorted by name, keys sorted).
- `compare(old_space, new_space)` returns removed, added and type-changed names. The type-changed names are folded into removed plus added.

**Why:** Ray Tune's objects carry no declared defaults and are awkward to compare or serialize, and the specs need defaults, fingerprints and membership checks. Alternative considered: Optuna distributions as the source of truth. They're serializable, but tie the user-facing definition to Optuna and still lack defaults.

### D3. Trial order: Optuna's random-startup threshold set to `n + m`

`tuning.py` builds:
```
OptunaSearch(
    space=to_tune(space), metric=..., mode=...,
    points_to_evaluate=seeds,                          # empty for fresh
    sampler=_StartupTPESampler(
        startup_proposals=len(seeds) + m,              # proposal-based
        seed=..., constant_liar=True),
)
wrapped in ConcurrencyLimiter(max_concurrent=K)
```
Ray enqueues `points_to_evaluate` into the Optuna study, so the seeds are the first ``len(seeds)`` *proposed* trials. Optuna 5.x's own ``n_startup_trials`` counts **completed** trials, not proposals, so at concurrency ``K`` up to ``K-1`` extra random trials would slip in — violating the spec's proposal-order boundary. ``_StartupTPESampler`` therefore gates on ``trial.number`` (assigned at ``ask()``, i.e. in proposal order; enqueued seeds get the first numbers): it samples randomly while ``trial.number < len(seeds) + m`` and delegates to TPE from then on, with the parent threshold at 0. ``constant_liar`` keeps TPE useful when trials run in parallel.

**Why:** this uses one searcher for both fresh and warm and needs no custom scheduler; it is the fallback anticipated in the risks below, promoted to the primary mechanism after measuring Optuna 5.1's behavior.

**Ordering caveat:** with `max_concurrent = K > 1`, trial *proposal* follows the order seeds, random, TPE, but trial *completion* can interleave. That's acceptable: the spec constrains the order in which trials are proposed.

### D4. Greedy uses a fixed list and FIFO scheduling

Greedy uses `BasicVariantGenerator(points_to_evaluate=seeds)` with `num_samples=len(seeds)` and `FIFOScheduler`. Fresh and warm use `ASHAScheduler(time_attr="training_iteration", max_t=num_boost_round, grace_period, reduction_factor)`, with defaults set in `config.py`.

**Why:** greedy must run exactly the seeds and nothing else, and must never prune. Alternative considered: `tune.grid_search` over a list of whole configs. That works, but grid search operates per key, so a list of whole configs needs a wrapper key, which makes the code less clear.

### D5. A custom per-round reporting callback in LightGBM

`trainable.py` trains with `lgb.train(..., valid_sets=[val], callbacks=[early_stopping(patience), report_each_round])`. The `report_each_round` callback calls Ray's report function with the validation metric every round. The trial's final report includes `best_iteration` and the outcome.

**Why:** Ray's built-in LightGBM callbacks have moved and been renamed across Ray 2.x releases. A roughly ten-line callback that we own avoids that churn. Two separate stopping mechanisms coexist: LightGBM's own early stopping ends a single trial, and ASHA stops trials relative to each other.

### D6. Data version is a hash of the split contents plus split config

`data.py`: `version = sha256(canonical split config JSON + for each split in (train, val, test): sorted column names + dtypes + pandas.util.hash_pandas_object(split, index=False))`. Before hashing, rows are sorted by time column and then by all columns, so row order from the loader doesn't matter.

**Why:** content hashing is the only reliable identity for full snapshots, which can restate old rows. Hashing *after* the hook and split matches the spec: the version is what the model trained on. Alternative considered: hashing the raw loader output. That misses changes to the hook or split. A separate `split_config` hash would also work, but one combined version is simpler to filter on.

### D7. MLflow layout

- **Experiment:** one per template instance, configurable.
- **Parent run:** opened by `session.py` before tuning. Its params and tags are listed in the experiment-tracking spec.
- **Child runs:** `MLflowLoggerCallback(tags={"mlflow.parentRunId": parent_id, "session_id": ...})`. The `mlflow.parentRunId` tag is what MLflow's UI uses for nesting.
- **Trials table:** after `tuner.fit()`, `session.py` builds it from the `ResultGrid` (configs, last results, outcomes) plus seed provenance, and logs it as `trials.jsonl` on the parent run. JSONL keeps nested configs readable and needs no pyarrow.
- **Parent run status** is set explicitly: `FINISHED` only after promotion succeeds, `FAILED` on any error, with the error text logged as a tag.

**Why the trials table is built from the driver rather than by querying child runs:** it's one file per parent run, so seed selection makes one artifact download per named run instead of searching child runs, and it doesn't depend on how the callback names runs.

### D8. Refit determines training length on the current validation set

For each candidate (challenger and champion):
1. If the candidate's exact config completed as a trial in this session, use that trial's `best_iteration`.
2. Otherwise, run one validation fit on the current training set with early stopping on the current validation set to get it. This is the usual case for the champion in fresh mode.
3. Refit on training plus validation with `num_boost_round = best_iteration` and the fixed session seed.

Both refit models are scored on the test set. Promotion is decided by `promotion.py`.

**Why:** this meets the spec's "training length determined from the current snapshot" without a second search, and reuses trial results when available. Alternative considered: scaling `best_iteration` up to account for the larger training set. It's a common heuristic, but adds a setting with no clear default. It can be added later.

### D9. Registry: one registered model, a `champion` alias, version tags

- MLflow Model Registry with a configurable model name.
- The winner's refit model is logged with `mlflow.lightgbm.log_model` on the parent run, registered, and given the `champion` alias.
- Version tags hold the full config as JSON, the data version, the session ID, both test scores, and the decision.
- The champion's config is read from the `champion` alias's version tags.

**Why aliases rather than registry stages:** MLflow has deprecated stages in favor of aliases. Only the winner is registered. The loser's test score is kept on the parent run.

### D10. Seed selection reads trials tables

`seeds.py` takes a list of `(session_meta, trials_rows)` and returns selected seeds with provenance.
- `tracking.py` loads each named parent run, checks that its status is `FINISHED` and that it has `trials.jsonl`, and reads it.
- Ages come from the parent runs' `start_time`.
- De-duplication uses canonical JSON of each config (keys sorted; floats in Python's `repr`, which round-trips exactly).
- The order of operations follows the spec: eligible trials, then percentile, then discount, then de-duplication, then search-space filtering, then the top-`n` cut.

### D11. Session orchestration

```
session.run(settings):
  validate settings (mode, n/m/budget, gamma, parents)           -> reject early
  open parent run (status RUNNING)
  promotion.require_runnable_baseline(registry, space, policy)   -> fail before tuning
  data   = data.prepare(loader, hook, split cfg)                 -> log version, schema
  if mode in (warm, greedy):
      parents = tracking.load_parents(ids)
      compat  = space.check(parents, current_space, policy)      -> force fresh?
      seeds   = seeds.select(parents, compat, n, gamma)          -> may be empty
      resolve fallback (warm -> fresh / greedy -> error)
  results = tuning.run(mode_run, seeds, m, budget, data)
  tracking.log_trials_table(results, provenance)
  outcome = promotion.decide(results, data, registry)            -> may raise
  tracking.close(parent, outcome)                                -> FINISHED / FAILED
```
Datasets are passed to trials through `tune.with_parameters`, which places them in the Ray object store once instead of copying them into every trial.

The champion-runnable check runs before tuning because it depends only on the registry and the current space. Without it, a forced-fresh session after a hyperparameter is removed would spend its whole budget and then fail at promotion. `promotion.run` repeats the check, since the registry can change during the session.

### D12. Python and library versions pinned

`pyproject.toml` pins `requires-python = ">=3.13,<3.14"`: 3.13 is the newest version for which Ray publishes wheels (confirmed at implementation time), and `uv` installs that interpreter. Libraries are pinned to the major or minor versions the code was written against: `ray[tune]>=2.60,<2.61`, `optuna>=5,<6`, `mlflow>=3.18,<4`, `lightgbm>=4,<5`, `pandas>=2,<4`, `scikit-learn>=1.3,<2` (for `fetch_openml`).

**Why:** Ray often lags behind new Python releases, so pinning Python avoids a broken first install. The tight Ray range is deliberate: trial outcome classification depends on how Ray 2.60 stops trials (`SystemExit` inside `tune.report`, see D5), so an upgrade should fail at dependency resolution rather than misclassify trials mid-session.

### D13. Demo dataset loading

`demo/bike_snapshots.py` downloads the hourly Bike Sharing data once, through `sklearn.datasets.fetch_openml` (dataset 42712) with a local `data_home`, and caches it as `hour.csv`. Month index is computed as `(year - first_year) * 12 + month`, and sessions split on it, so the one-month windows fall exactly on month boundaries. Snapshot `k` keeps month indexes 1 to `k`. Target: hourly rental count. Metric: RMSE, minimized.

As implemented: OpenML 42712 is read with `parser="liac-arff"`, because scikit-learn's default pandas ARFF parser fails on its boolean categories under pandas 3. Its columns are mapped onto the UCI schema: label codes for season, weather and the booleans, and UCI's scaling for temperature, feel-temperature and wind speed. The result reproduces the UCI CSV exactly, so both sources give the same snapshots and data versions.

**Fallback:** if the OpenML download or mapping fails, use the UCI hourly CSV, cached the same way. The loader interface doesn't change.

## Risks / Trade-offs

- **[Enqueued Optuna trials may not count toward `n_startup_trials` in some version]** → Confirmed against Optuna 5.1: its startup check counts completed trials, not proposals. Resolved by `_StartupTPESampler`, which gates on `trial.number` so the seeds → random → TPE boundary holds in proposal order at any concurrency (D3). A simulated-concurrency test drives the searcher in batches and asserts the boundary at several concurrencies.
- **[Ray Tune API changes (`tune.report` vs. `train.report`, callback locations)]** → Ray calls live only in `trainable.py` and `tuning.py`, with the Ray version range pinned (D5, D12).
- **[`hash_pandas_object` output could change across pandas versions, giving a new data version for identical data]** → Record the pandas version on each parent run. A spurious new version only causes re-evaluation, which is already the default, so it's safe, just slower.
- **[A single refit per candidate makes promotion noisy]** → Same seed for both refits, a configurable margin, and both scores recorded so users can judge. Averaging over several seeds is a possible later addition.
- **[ASHA can prune a seed trial in warm mode]** → Accepted. A seed that does badly on new data should be pruned, and its outcome is still recorded.
- **[Users pick poor parent runs or a poor `gamma`]** → Documented as the user's responsibility (proposal, Impact). Every selected seed's provenance is recorded so the choice can be audited.
- **[One incompatible parent forces the whole session to start fresh]** → A deliberately conservative first version. A later change could drop just that parent instead.
- **[Concurrent trials make completion order differ from proposal order]** → The spec constrains proposal order only (D3).
- **[The OpenML Bike Sharing version may differ from expectations]** → UCI CSV fallback (D13).

## Migration Plan

None. This is a new project with no existing users or data.

## Open Questions

- ~~Default ASHA settings and the demo's per-session budget.~~ Resolved: `grace_period = 10`, `reduction_factor = 3` and `max_concurrent = 4` (`config.py`). The demo uses budgets of 10–12 trials per session, about 35 seconds per session on a laptop CPU (the four-session demo took 137 s).
- Whether to also register the losing candidate under a `challenger` alias for inspection. This doesn't affect promotion behavior and can be added later.
