# hpo-template

A small-data MLOps template for hyperparameter optimization with **Ray Tune +
Optuna (TPE + ASHA) + MLflow**, driven from Python through a scikit-learn
style search estimator. Models and data are small enough that no sharding or
distributed training is needed.

The template carries good *configurations* (not model weights) forward across
data refreshes, keeps scores honest when the data changes underneath them, and
promotes a new model only when it beats the current champion on data the search
never saw.

## Quickstart

The workflow looks like a scikit-learn search: load data, split it, define a
pipeline and a search space, `fit` a search object, score on held-out data,
inspect results. (This exact script runs in the test suite.)

```python
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import StandardScaler

from hpo_template import HPOSearchCV, StepwisePipeline

# 1. Load and split your data (here: synthetic).
rng = np.random.default_rng(0)
X = pd.DataFrame({"x1": rng.normal(size=400), "x2": rng.normal(size=400)})
y = 2 * X["x1"] + X["x2"] + rng.normal(scale=0.1, size=400)
X_train, X_test = X.iloc[:320], X.iloc[320:]
y_train, y_test = y.iloc[:320], y.iloc[320:]

# One validation split (the last 20% of the training rows) enables pruning.
fold = np.full(len(X_train), -1)
fold[-64:] = 0

# 2. Define the pipeline and the search space.
estimator = StepwisePipeline([
    ("scale", StandardScaler()),
    ("model", LGBMRegressor(n_estimators=100, verbosity=-1)),
])
param_distributions = {
    "model__learning_rate": FloatDistribution(0.01, 0.3, log=True),
    "model__num_leaves": IntDistribution(8, 64),
}

# 3. Fit the search: one fit runs one HPO session.
search = HPOSearchCV(
    estimator,
    param_distributions,
    cv=PredefinedSplit(fold),
    scoring="neg_root_mean_squared_error",
    n_trials=4,
    enable_pruning=True,
    max_iter=100,
    random_state=0,
)
search.fit(X_train, y_train)

# 4. Score on held-out data and inspect.
print(search.score(X_test, y_test))
search.summary()
```

State lives in a local SQLite store (`./mlruns/mlflow.db`, created on first
run, or `MLFLOW_TRACKING_URI` / `tracking_uri=`); inspect it with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///$PWD/mlruns/mlflow.db
```

## Run modes

Each `fit` runs exactly one session, in one mode:

| Mode | What it does |
|---|---|
| `fresh` | A new search: `n_startup_trials` random trials, then guided (TPE) search, up to `n_trials`. |
| `warm` | The best `n_seeds` configs from the parent sessions you name are re-evaluated first on the current data, then `n_startup_trials` random trials, then guided search. |
| `greedy` | No search: exactly the best `n_seeds` configs from the parent sessions, retrained verbatim on the current data. FIFO, never pruned. |

`parents` takes **parent run IDs** (strings), so chained searches work the
same in one process and across processes:

```python
s1 = HPOSearchCV(estimator, param_distributions, ...).fit(X_train, y_train)
s2 = HPOSearchCV(estimator, param_distributions, ...,
                 mode="warm", parents=[s1.parent_run_id_],
                 n_seeds=3, n_startup_trials=2, n_trials=8).fit(X_train, y_train)
s3 = HPOSearchCV(estimator, param_distributions, ...,
                 mode="greedy", parents=[s2.parent_run_id_],
                 n_seeds=3).fit(X_train, y_train)
```

Mode-specific parameters: `n_trials` (total budget), `n_seeds` (configs
carried from parents), `n_startup_trials` (random trials before TPE), `gamma`
(age discount in `(0, 1]`: a candidate from a parent `k` sessions back scores
`percentile * gamma**k`), and `policy` for added hyperparameters (`"defaults"`
fills declared `param_defaults` into old configs; `"fresh"` forces a fresh
start).

**Warm vs greedy when the space changed.** In `warm`, seeds outside the
current distributions are dropped with a `SeedDroppedWarning` (each drop is
also recorded on the parent run); removed or type-changed hyperparameters
force a fallback to `fresh`, recorded as `fallback_reason_`. `greedy` ignores
the search space entirely: it retrains the parents' configs verbatim,
skipping distribution and default validation, and fails only if the estimator
itself rejects a parameter name. Use a different `random_state` per session:
with the same seed, the random startup trials repeat the identical random
stream. As in scikit-learn, `random_state` takes an int, a NumPy
`RandomState`, or `None` (draw from NumPy's global random state, so
unseeded sessions differ).

## Cross-validation and scoring

`cv` accepts everything `sklearn.model_selection.check_cv` accepts: an
integer, a splitter object, or an iterable of index pairs. `groups` passed to
`fit(X, y, groups=...)` reach group-aware splitters. An integer `cv` with a
classifier stratifies, as in scikit-learn.

`scoring` accepts a scorer name or scorer object; greater is always better,
so error metrics go through their negated scorers
(`"neg_root_mean_squared_error"`) or scorers declared with
`greater_is_better=False`. The scorer drives ranking, pruning, seed
selection and promotion. `scoring=None` uses the estimator's own `score`.

## StepwisePipeline and pruning

`enable_pruning=True` prunes poor trials early with ASHA, and requires:

- a `StepwisePipeline` whose final estimator trains step by step — LightGBM's
  scikit-learn estimators (one step per boosting round) or any estimator with
  `partial_fit` (one step per pass), and
- a **single validation split** (`cv` yielding exactly one split, e.g.
  `PredefinedSplit` or `ShuffleSplit(n_splits=1)`), which is how ASHA is
  normally used.

With multi-fold cross-validation, run with `enable_pruning=False`: every
trial is then a single fit per fold and nothing is pruned. A final step such
as `CalibratedClassifierCV` is not step-wise (a documented limitation); it
runs unpruned.

`max_iter` is ASHA's step budget (`max_t`), **not** an estimator setting: the
search never changes the final estimator's parameters, so a fixed or searched
LightGBM `n_estimators` is honored. Step-wise training ends at the
estimator's own length, its configured early stopping (measured on the
scorer value; `grace_period`/`reduction_factor` configure the pruning
schedule), or `max_iter`, whichever comes first. The step with the best
validation score is the trial's *training length*: the search's refit and
promotion refits train the final estimator for exactly that many steps.

## Classification

Classifiers work as in scikit-learn: stratified folds for integer `cv`,
scorers like `roc_auc`, `neg_log_loss` and `f1_macro`, and
calibration/threshold meta-estimators inside the pipeline (unpruned). A
fitted search exposes `classes_`; `predict_proba` columns follow `classes_`
order; models are trained on, and predict, the original labels — including
registered champions loaded from the registry.

## Data provenance

Splitting is yours; provenance is automatic. The data passed to `fit` is
logged to the session's parent run as an MLflow **training dataset input**,
and the data passed to `score`/`promote` as a **test dataset input**, each
with a full-content digest (every row, in order, with column names and
dtypes — MLflow's default digest only samples leading rows, so the template
supplies its own). The CV splitter, a digest of the materialized folds, and
a best-effort scorer description are recorded alongside, so sessions on
identical data with different folds or metrics are distinguishable. An
optional `data_label` adds a human-readable name.

For temporal data, `temporal_split(df, time_col, window)` splits off the most
recent window (an int in the time column's units, or a `pd.DateOffset`);
applied twice it yields test, validation and training sets.

## Promotion

`fit` alone never touches the registry. Promotion is an explicit step:

```python
search.fit(X_train, y_train)
search.promote(X_test, y_test)   # refit, compare, register
```

`promote` refits the current champion's config on the data retained by `fit`
(a fitted search keeps its training data and folds for exactly this, so a
pickled search is as large as its data), scores champion and challenger with
the session's scorer on the test data, and registers the winner as a new
model version carrying the `champion` alias. The challenger must win by more
than `promotion_margin` (in scorer units). A retained champion still gains a
new version refit on the current data. Both refits use one common, recorded
refit seed (derived from `random_state`, or generated and logged when it is
`None`), applied to every `random_state` parameter after the config is
resolved — the registered version stores the actual seeded config.

Champion configs must be runnable: same estimator identity (step names plus
each step type's `module:qualname`) in every mode, current-space names in
fresh/warm (out-of-bounds values are fine), verbatim `set_params` acceptance
in greedy. An unrunnable champion fails the session before any trial runs
unless `allow_no_baseline=True`, which promotes the challenger with the
decision "promoted without baseline". Each fitted search can be promoted
once; failures are recorded on the parent run (`hpo.promotion_error`) without
changing its completed status.

## Tracking

Every session is one parent run (parameters, search-space definition and
fingerprint, estimator identity, CV and scorer provenance, data version) with
one child run per trial and a `trials.jsonl` table. `fit` marks the parent
FINISHED; `score` and `promote` log to it afterwards (test scores, test
datasets, promotion decision), and their errors are recorded as tags without
changing its status — a failed `score` never costs you a seed source.

## Shared storage

By default, artifacts (the trials table, and the models logged by
`promote`) and Ray Tune's per-trial results are written to the local disk
of the machine that calls `fit`. Two URI parameters move them:

```python
from hpo_template import HPOSearchCV

search = HPOSearchCV(
    estimator,
    param_distributions,
    artifact_location="/mnt/shared/hpo/artifacts",  # MLflow artifacts
    storage_path="/mnt/shared/hpo/ray-results",     # Ray Tune trial results
    n_trials=2,
)
search.fit(X_train, y_train)
```

Only **local storage** is supported and tested: plain paths and `file:`
URIs. Sharing state across machines therefore means a filesystem mounted at
the same path on every machine (e.g. NFS). Shared artifact storage alone is
not enough either: sessions on different machines also need a shared
`tracking_uri` (e.g. a tracking server).

An experiment's artifact location is fixed when the experiment is created;
to store artifacts elsewhere, use a new `experiment_name`.

Remote backends (object stores and the like) are an **unsupported, untested
extension point**: one registration makes `fit` accept and check a URI
scheme, while MLflow and Ray still do the actual I/O through their own
backends. Register S3 before `fit`:

```python
from hpo_template.storage import StorageBackend, register_backend

register_backend(StorageBackend("s3", client_module="boto3", package="boto3"))
search = HPOSearchCV(estimator, param_distributions,
                     artifact_location="s3://my-bucket/hpo")
```

Other schemes follow the same pattern: `gs` needs `gcsfs`, `wasbs` needs
`azure-storage-blob`, `abfss` needs `azure-storage-file-datalake`, and
`mlflow-artifacts` needs no client package. Run a small smoke session
against a new backend before a large one. For `storage_path`, Ray only
resolves schemes `pyarrow.fs` supports (e.g. `s3`, `gs`, `hdfs`), whatever
is registered. `RAY_STORAGE`, when it supplies the trial-results storage,
is checked like `storage_path`.

Credentials never go in the URI (user info and query strings are rejected,
and never recorded): each backend reads them from its standard environment
and credential chain (e.g. `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`).

## Concurrency and clusters

Three parameters control how trials use compute, named the way Ray names
them:

- `max_concurrent_trials` (default 4): how many trials run at once.
- `resources_per_trial`: what each trial reserves while it runs —
  `{"cpu": m, "memory": k}` with a whole-number `cpu` ≥ 1 and `memory` in
  bytes or as a size string (`"4GB"`, `"4GiB"`). The default reserves 1 CPU.
  Each trial runs entirely on one machine; concurrent trials go to whichever
  nodes have room.
- `ray_address`: which Ray instance trials run on (see below).

On one machine, nothing else is needed:

```python
from hpo_template import HPOSearchCV

search = HPOSearchCV(
    estimator,
    param_distributions,
    max_concurrent_trials=2,          # at most 2 trials at once
    resources_per_trial={"cpu": 1},   # each trial reserves 1 CPU
    n_trials=4,
)
search.fit(X_train, y_train)
```

Before anything is recorded, `fit` checks that some alive node can fit one
trial's reservation; a request no node can satisfy fails instead of waiting
forever. The parent run records the concurrency, the resolved per-trial
resources, and the cluster address actually connected to; each child run
records the ID of the node its trial ran on.

**Joining a cluster.** Start Ray on each machine (`ray start --head` on one,
`ray start --address=<head>:6379` on the others), then either pass
`ray_address="auto"` (or the head address) on a cluster node, set the
`RAY_ADDRESS` environment variable, or submit the whole script with
`ray job submit`. With no `ray_address` and no `RAY_ADDRESS`, a session
always runs on a new local instance — even on a machine that belongs to a
cluster — so joining is never accidental. Ray Client (`ray://...`)
addresses are rejected: run the script on a cluster node or submit it as a
job instead. For custom `ray.init(...)` options (a `runtime_env`, a
namespace, logging), call `ray.init(...)` yourself before `fit` and leave
`ray_address` unset; the search reuses the process's existing connection.
Setting `ray_address` while the process is already connected (other than by
an earlier `fit` with the same `ray_address`) fails `fit` instead of
silently running on the wrong cluster; call `ray.shutdown()` first to switch. When the search connects to a
cluster itself it ships `hpo_template` to the workers, but everything else —
the same Python environment, and any modules that define your estimators or
scorers — must already be installed on every node.

**Storage across nodes.** With more than one node, per-trial results must
land somewhere every node can read: set `storage_path` (and `tracking_uri`)
to a shared location as described in "Shared storage". If several nodes are
alive while trial results use local storage, `fit` warns and records the
warning on the parent run. Without a shared `tracking_uri`, sessions from
different machines don't see each other's parents and champions.

**Threads and `n_jobs`.** Each trial's native thread pools (OpenMP, BLAS)
are limited to its reserved CPU count, so concurrent trials don't
oversubscribe a node. LightGBM's `n_jobs` left unset means "every core" to
LightGBM itself, so trials resolve an unset `n_jobs` to the trial's CPU
count — on the trial's internal clone only, so the recorded config and
`best_estimator_` keep your value, and a thread count you set explicitly
always wins. Other joblib-style `n_jobs` parameters are yours to size —
keep them at or below the trial's `cpu`. The refits on the driver (the best
estimator after `fit`, and the champion/challenger refits in `promote`)
train one model at a time with no limit, using the whole driver machine.

## Running the demo

The demo simulates monthly full data snapshots from the public Bike Sharing
(hourly) dataset and walks through the modes plus promotion:

1. a `fresh` session on snapshot 6,
2. a `warm` session on snapshot 7, seeded from session 1,
3. a `greedy` session on snapshot 8, seeded from session 2,
4. a `warm` session on snapshot 9, seeded from sessions 2 and 3 with
   `gamma = 0.8`.

The first run downloads the dataset once (OpenML, with the UCI CSV as
fallback) into `demo/data/`; later runs work offline. Everything runs on CPU
in a few minutes.

```bash
uv sync
uv run python demo/run_demo.py
```

Each session prints its summary (mode requested and run, data version, trial
outcomes, best validation score, test scores, promotion decision). The
walkthrough writes a fresh tracking store and registry to `./demo_runs/`:

```bash
uv run mlflow ui --backend-store-uri sqlite:///$PWD/demo_runs/mlflow.db
```

The demo script also shows the sliding-window preprocessing example (off by
default): pass `sliding_window_months=6` to keep only the most recent 6
months before splitting.

## Migrating from the CLI template

The `hpo` CLI, `user_config.py`, `UserConfig`/`SessionSettings`, the
loader/hook/`SplitConfig` pipeline and the `Param` search space are removed;
the API above replaces them (a CLI may be layered back later). For tracking
stores written by the old template:

- **Old parent sessions** recorded bare hyperparameter names
  (`learning_rate`, not `model__learning_rate`), so a warm session naming one
  falls back to fresh with the name mismatch as the recorded reason. Seed
  from sessions recorded by the new API instead.
- **Old champions** carry no estimator identity and read as
  `legacy-lightgbm`, so they are not runnable against any current estimator:
  promote once with `allow_no_baseline=True`, or start a new `model_name`.
- Sessions recorded by the old template keep their recorded metric direction
  for seed ranking; new sessions always record `maximize`.

## Development

```bash
uv sync
uv run pytest
```

The demo tests use the cached dataset in `demo/data/` when it exists and
download it otherwise. On a clean checkout with no network they are skipped,
not failed.

## License

MIT, see [LICENSE](LICENSE).
