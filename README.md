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
from sklearn.preprocessing import StandardScaler

from hpo_template import HoldoutSearch, StepwisePipeline

# 1. Load and split your data (here: synthetic).
rng = np.random.default_rng(0)
X = pd.DataFrame({"x1": rng.normal(size=400), "x2": rng.normal(size=400)})
y = 2 * X["x1"] + X["x2"] + rng.normal(scale=0.1, size=400)
X_train, X_test = X.iloc[:320], X.iloc[320:]
y_train, y_test = y.iloc[:320], y.iloc[320:]

# 2. Define the pipeline and the search space.
estimator = StepwisePipeline([
    ("scale", StandardScaler()),
    ("model", LGBMRegressor(n_estimators=100, verbosity=-1)),
])
param_distributions = {
    "model__learning_rate": FloatDistribution(0.01, 0.3, log=True),
    "model__num_leaves": IntDistribution(8, 64),
}

# 3. Fit the search: one fit runs one HPO session. The last 20% of the
# training rows are the validation split; pruning is on by default.
search = HoldoutSearch(
    estimator,
    param_distributions,
    scoring="neg_root_mean_squared_error",
    n_trials=4,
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
s1 = HoldoutSearch(estimator, param_distributions, ...).fit(X_train, y_train)
s2 = HoldoutSearch(estimator, param_distributions, ...,
                   mode="warm", parents=[s1.parent_run_id_],
                   n_seeds=3, n_startup_trials=2, n_trials=8).fit(X_train, y_train)
s3 = HoldoutSearch(estimator, param_distributions, ...,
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

## Validation and scoring

Two search classes share one session pipeline; they differ in how trials
are validated:

- **`HoldoutSearch`** scores every trial on one train/validation split.
  `validation` is a fraction strictly between 0 and 1 (default `0.2`): the
  last `ceil(fraction × n_rows)` rows, in the order given, are the
  validation rows — never shuffled or stratified (Keras's
  `validation_split` convention, chosen for temporally ordered data). It
  also accepts a splitter yielding exactly one split or an iterable
  holding exactly one train/validation index pair. Integers, booleans and
  `None` are rejected — `validation=5` can never mean 5 folds.
- **`CVSearch`** scores every trial as the mean over the folds of `cv`,
  which accepts everything `sklearn.model_selection.check_cv` accepts: an
  integer (`None` means 5-fold), a splitter object, or an iterable of
  index pairs. An integer `cv` with a classifier stratifies, as in
  scikit-learn.

`groups` passed to `fit(X, y, groups=...)` reach group-aware splitters.
Pick the alternative that matches your data:

- classifiers wanting a shuffled single split:
  `validation=StratifiedShuffleSplit(n_splits=1)`;
- grouped data: `validation=GroupShuffleSplit(n_splits=1)` — combining a
  fraction with `groups` is an error, because the fraction would ignore
  them;
- time-bucketed data, where a row-count cut can land mid-period:
  `validation=PredefinedSplit(...)`, built from `temporal_split`, as the
  demo does.

`scoring` accepts a scorer name or scorer object; greater is always better,
so error metrics go through their negated scorers
(`"neg_root_mean_squared_error"`) or scorers declared with
`greater_is_better=False`. The scorer drives ranking, pruning, seed
selection and promotion. `scoring=None` uses the estimator's own `score`.

## StepwisePipeline and pruning

`HoldoutSearch` prunes poor trials early with ASHA, on by default
(`enable_pruning=True`). It requires a `StepwisePipeline` whose final
estimator trains step by step. Which estimators train step by step is
defined by *step adapters* (see the next section): the built-in adapters
cover LightGBM's scikit-learn estimators and, with the `xgboost` extra,
XGBoost's (one step per boosting round) — plus any estimator with
`partial_fit` (one step per pass) — and you can add the step protocol or
your own adapter. Enabling pruning on
anything else fails at `fit`, naming the final estimator and both ways
out: `enable_pruning=False` (every trial is then a single fit and nothing
is pruned) or `CVSearch`. `CVSearch` has no pruning parameters at all, so
"pruning with multi-fold cross-validation" cannot be expressed. A final
step such as `CalibratedClassifierCV` is not step-wise (a documented
limitation): with it, use `enable_pruning=False` or `CVSearch`.

`max_iter` is the search's step budget — counted in whatever one step is
for the final estimator (a boosting round, a `partial_fit` pass, an
epoch) — **not** an estimator setting: the search never changes the final
estimator's parameters. Training ends at the final estimator's own
declared length (a fixed or searched `n_estimators`, a protocol
estimator's declared epochs), its own patience (measured on the scorer
value), or `max_iter`, whichever comes first; `max_iter` is the pruning
schedule's ceiling and should be at least the declared length. For
`partial_fit` finals there is no declared length and no patience: each
step is one pass and training runs exactly `max_iter` passes — the
estimator's own iteration limits and early stopping do not apply on this
path — so set the budget to the pass count you want.
`grace_period`/`reduction_factor` configure the pruning schedule. The step
with the best validation score is the trial's *training length*: the
search's refit and promotion refits train the final estimator for exactly
that many steps. With pruning enabled, a trial's score — and so
`best_score_` — is the best it reported at any step, which is not directly
comparable with `CVSearch` scores.

## Step adapters, the step protocol and the conformance check

Every final estimator becomes step-wise through exactly one *step
adapter*, matched in a fixed order:

1. adapters you register with
   `hpo_template.stepwise.register_step_adapter` (most recent first);
2. the **step protocol** implemented on the estimator itself —
   `fit_step(X, y)` (required; one step per call, starting from scratch on
   the first call), plus `get_step_limit()` and `get_step_patience()`
   (optional; the declared length and patience, used exactly like the
   boosting libraries' `n_estimators` and early stopping) and
   `device_params(gpu)` (optional; the parameter settings that place the
   estimator, given whether a GPU is available — called only in sessions
   that reserve GPUs). After a refit the model is moved to the CPU and its
   configured device restored, so `predict` should move inputs to where the
   model is, not to the configured device;
3. the built-in LightGBM adapter and, with the `xgboost` extra
   (`uv sync --extra xgboost` / `pip install 'hpo-template[xgboost]'`), the
   XGBoost adapter — one step per boosting round, patience from
   `early_stopping_rounds`, declared length from `n_estimators`. XGBoost
   handles labels exactly as it does in a plain fit: labels it rejects
   (such as strings) fail with XGBoost's own error, and an unset `n_jobs`
   is resolved to the trial's CPU count on the trial's clone only, like
   LightGBM's;
4. the generic `partial_fit` fallback: one step per pass, no patience, no
   declared length — a trial that is not pruned runs the whole budget.

Anything matching nothing is reported as not step-wise, with an error
naming the estimator and the ways out. One deliberate rejection: a plain
`skorch` net has a `partial_fit` that trains `max_epochs` epochs per call,
so it is not step-wise; the error points to the recipe in
`recipes/skorch_step.py`, which subclasses `NeuralNet` with the step
protocol (one epoch per step).

To make a third-party estimator step-wise you cannot modify, subclass
`LoopStepAdapter` (the common case: you run the loop, implementing only
`step(final, Xt, y, first, classes)`) or `CallbackStepAdapter` (the
library runs the loop and you score a view of the model per step, as the
built-in boosting adapters do), implement `matches`, and register the
instance:

```python
from hpo_template.stepwise import LoopStepAdapter, register_step_adapter

class MyAdapter(LoopStepAdapter):
    name = "my-library"
    step_method = "train_one_epoch"  # set when one step is one method call

    def matches(self, final):
        return isinstance(final, MyEstimator)

    def step(self, final, Xt, y, *, first, classes):
        final.train_one_epoch(Xt, y)

register_step_adapter(MyAdapter())
```

The registration takes part in matching for every session started after
it in that process, including that session's trials (the driver resolves
the adapter once at `fit` and ships it with the trial payload). Because of
that shipping, **adapter classes must live in importable modules** — an
adapter defined in a script or notebook cannot reach the workers.

`hpo_template.testing.check_stepwise` verifies any adapter or protocol
estimator on small data, without Ray or MLflow: step numbering, patience
stopping at the right step, exact-length refit call counts and prediction
equivalence, parameters unchanged after stepping, classifier step views,
and the adapter pickle round-trip. It fails with a message naming the
violated property:

```python
from hpo_template.testing import check_stepwise

check_stepwise(my_stepwise_pipeline, X, y)
```

The generic check never infers how many epochs a library performs inside
one step call; the neural-net recipes below carry that library-specific
equivalence test.

## Neural-net recipes (PyTorch and Keras)

PyTorch (via skorch) and Keras (via scikeras) are step-wise through the
step protocol, not built-in adapters. The project ships two reference
recipes — `recipes/skorch_step.py` and `recipes/keras_step.py` — that are
**copyable user code, not part of the installed package**: copy a recipe
into your project, adapt the model, and own it. Both recipes make the
wrapper satisfy the protocol with one epoch per step:

- the skorch recipe's `fit_step` runs `partial_fit` with `max_epochs`
  pinned to 1 for the call (restored afterwards). A *plain* skorch net
  reaching the generic `partial_fit` fallback would train `max_epochs`
  epochs per step, so the template rejects it at `fit` with an error
  pointing to this recipe — subclass it instead.
- the Keras recipe relies on scikeras's `partial_fit`, which already
  trains exactly one epoch per call and continues from the current epoch
  index.
- both wrappers' own validation split and early stopping are disabled
  while stepping (`train_split=None`; `fit__validation_split=0`): the
  template validates every step with the session's scorer on the
  session's own validation split, so a second, competing validation
  inside the estimator would only waste rows and disagree with the
  pruning metric.
- both expose the declared length (`max_epochs` / `epochs`) and a
  `step_patience` constructor argument, used exactly like the boosting
  libraries' `n_estimators` and `early_stopping_rounds`: the search's
  refit retrains the best config for exactly the best step's number of
  epochs.
- the skorch recipe rejects `ReduceLROnPlateau`: skorch rebuilds the
  scheduler on every `partial_fit`, so a plateau scheduler's history
  cannot survive one-epoch steps and a stepped fit would follow a
  different schedule than a plain fit. Epoch-counted schedulers
  (`StepLR`, ...) are unaffected.
- the skorch recipe leaves `device` unset (`None`) rather than skorch's
  `"cpu"`: it trains on CPU by default and on the GPU in trials that
  reserve one.
- run Keras on the torch or JAX backend (`KERAS_BACKEND=torch`): the
  recipe sets `fit__shuffle=False` (Keras reseeds its per-epoch shuffle on
  every `fit` call, so with shuffling on, N single-epoch steps are not
  replay-equal to one N-epoch fit), and TensorFlow's thread pools ignore
  the trial's thread environment (see "Threads: pitfalls" above).

Both recipes pass the generic `check_stepwise`, and each carries a
library-specific equivalence test — N protocol steps with a fixed seed
equal an ordinary fit of the corresponding library estimator configured
for N epochs — run in CI against the locked dependency versions
(`uv sync --locked --extra torch --extra keras`). The skorch recipe also
accepts a `step_seed` so every fresh clone (each trial, each refit)
replays the same training.

```python
from recipes.skorch_step import StepNeuralNetRegressor

net = StepNeuralNetRegressor(
    module=MyModule,
    max_epochs=50,      # the declared length: one step per epoch
    step_patience=5,    # patience, measured with the session's scorer
    step_seed=0,        # reproducible trials and refits
    lr=0.01,
)
pipe = StepwisePipeline([("scale", StandardScaler()), ("model", net)])
search = HoldoutSearch(pipe, param_distributions, max_iter=50)
```

The `[torch]` extra installs torch (CPU wheels) + skorch; `[keras]`
installs keras + scikeras (`uv sync --extra torch --extra keras`).

## Classification

Classifiers work as in scikit-learn: stratified folds for an integer `cv`
on `CVSearch`, scorers like `roc_auc`, `neg_log_loss` and `f1_macro`, and
calibration/threshold meta-estimators inside the pipeline (not step-wise,
so run them with `enable_pruning=False` or `CVSearch`). A
fitted search exposes `classes_`; `predict_proba` columns follow `classes_`
order; models are trained on, and predict, the original labels — including
registered champions loaded from the registry.

## Data provenance

Splitting is yours; provenance is automatic. The data passed to `fit` is
logged to the session's parent run as an MLflow **training dataset input**,
and the data passed to `score`/`promote` as a **test dataset input**, each
with a full-content digest (every row, in order, with column names and
dtypes — MLflow's default digest only samples leading rows, so the template
supplies its own). The validation splitter (for both protocols, under the
same recorded parameter), a digest of the materialized folds, and a
best-effort scorer description are recorded alongside, so sessions on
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

A champion's training length comes only from the current session, across
protocols too: a `CVSearch` promoting over a champion registered by a pruned
`HoldoutSearch` refits the champion with one full-length fit rather than its
best-step length, because the current session has no step-wise training to
take a length from.

### Promotion concurrency

Every registered version records the champion it was compared against in its
`baseline_champion_version` tag (`none` for a first promotion or a promotion
without baseline), so the champion history can be audited.

Promotions of the same model started by processes that **share a local
temporary directory** (in practice, the same machine or container) are
serialized by a local lock: one promotion finishes before the next reads the
champion.

The library does **not** coordinate promotions started by **independent
drivers** (separate machines, containers or pods). Running at most one
promotion of a model at a time is the job of whatever schedules the
sessions, for example:

```yaml
# Kubernetes CronJob
spec:
  concurrencyPolicy: Forbid
```

```python
# Databricks Jobs
{"max_concurrent_runs": 1}
```

```python
# Airflow DAG
DAG(..., max_active_runs=1)
```

As a safety net, promotion re-reads the champion after its comparison and
before recording its decision or moving the alias. If another session
changed the champion in between, promotion raises
`hpo_template.promotion.ConcurrentPromotionError`: the champion is left
unchanged, no decision is recorded on the run, the run is tagged
`hpo.promotion_conflict`, and the version this promotion registered stays in
the registry marked `hpo.promotion_status=conflict` (its `decision` tag
reads "not promoted: concurrent promotion"). A conflicted session cannot be
promoted again — re-fit the search on the current data and promote the new
session. A few milliseconds remain between the re-check and the alias update
(MLflow has no compare-and-set on aliases), which is why scheduler
serialization is the contract and the re-check only a safety net.

## Tracking

Every session is one parent run (parameters — including the validation
`protocol`, `holdout` or `cv`, and `enable_pruning`; the step budget and
pruning schedule are recorded for holdout sessions only — plus the
search-space definition and fingerprint, estimator identity, validation and
scorer provenance, data version) with one child run per trial and a
`trials.jsonl` table. `fit` marks the parent FINISHED; `score` and
`promote` log to it afterwards (test scores, test datasets, promotion
decision), and their errors are recorded as tags without changing its
status — a failed `score` never costs you a seed source. Parents work
across protocols: a session of either class can seed a warm or greedy
session of the other.

## Shared storage

By default, artifacts (the trials table, and the models logged by
`promote`) and Ray Tune's per-trial results are written to the local disk
of the machine that calls `fit`. Two URI parameters move them:

```python
from hpo_template import CVSearch

search = CVSearch(
    estimator,
    param_distributions,
    artifact_location="/mnt/shared/hpo/artifacts",  # MLflow artifacts
    storage_path="/mnt/shared/hpo/ray-results",     # Ray Tune trial results
    n_trials=2,
)
search.fit(X_train, y_train)
```

**Local storage** (plain paths and `file:` URIs) and **S3-API object
storage** (`s3://` URIs) are supported and tested. Local storage needs no
setup; sharing state across machines with it means a filesystem mounted at
the same path on every machine (e.g. NFS). Shared artifact storage alone is
not enough either: sessions on different machines also need a shared
`tracking_uri` (e.g. a tracking server).

An experiment's artifact location is fixed when the experiment is created;
to store artifacts elsewhere, use a new `experiment_name`.

**S3-API storage** works out of the box for both parameters — against AWS
or any S3-compatible service:

```python
search = CVSearch(
    estimator,
    param_distributions,
    artifact_location="s3://mlflow/hpo",        # MLflow artifacts
    storage_path="s3://ray-results/hpo",        # Ray Tune trial results
)
```

The endpoint (for a service other than AWS) and the credentials come only
from the standard AWS environment and credential chain — `AWS_ENDPOINT_URL`,
`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, instance roles and so on —
never from the URI or a search parameter, so the same URI addresses the
same bucket on any S3-API service. Trial-results storage needs nothing
beyond Ray itself (pyarrow); an `s3://` **artifact location** additionally
needs `boto3`, available as the `s3` extra (`uv sync --extra s3` /
`pip install 'hpo-template[s3]'`).

Other schemes remain an **unsupported, untested extension point**: one
registration makes `fit` accept and check a URI scheme, while MLflow and
Ray still do the actual I/O through their own backends. `gs` needs `gcsfs`,
`wasbs` needs `azure-storage-blob`, `abfss` needs
`azure-storage-file-datalake`, and `mlflow-artifacts` needs no client
package:

```python
from hpo_template.storage import StorageBackend, register_backend

register_backend(StorageBackend("gs", client_module="gcsfs", package="gcsfs"))
search = CVSearch(estimator, param_distributions,
                  artifact_location="gs://my-bucket/hpo")
```

Registering a scheme that is already built in (e.g. `s3`) replaces the
built-in backend. Run a small smoke session against a new backend before a
large one. For `storage_path`, Ray only resolves schemes `pyarrow.fs`
supports (e.g. `s3`, `gs`, `hdfs`), whatever is registered. `RAY_STORAGE`,
when it supplies the trial-results storage, is checked and recorded like
`storage_path`.

Credentials never go in the URI (user info and query strings are rejected,
and never recorded): each backend reads them from its standard environment
and credential chain (e.g. `AWS_*`, `GOOGLE_APPLICATION_CREDENTIALS`).

## Concurrency and clusters

Three parameters control how trials use compute, named the way Ray names
them:

- `max_concurrent_trials` (default 4): how many trials run at once.
- `resources_per_trial`: what each trial reserves while it runs —
  `{"cpu": m, "memory": k, "gpu": g}` with a whole-number `cpu` ≥ 1,
  `memory` in bytes or as a size string (`"4GB"`, `"4GiB"`), and `gpu` as
  described under "GPUs" below. The default reserves 1 CPU and no GPU.
  Each trial runs entirely on one machine; concurrent trials go to whichever
  nodes have room.
- `ray_address`: which Ray instance trials run on (see below).

On one machine, nothing else is needed:

```python
from hpo_template import CVSearch

search = CVSearch(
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

**GPUs.** Trials run on CPU unless you opt in, even on a machine with GPUs:

```python
search = HoldoutSearch(
    estimator,
    param_distributions,
    max_concurrent_trials=4,
    resources_per_trial={"cpu": 2, "gpu": 0.5},   # two trials per GPU
)
```

`gpu` is 0, a fraction from 0.0001 up to (not including) 1 with at most
four decimals, or a whole number. If no alive node has the GPUs, `fit` fails
before anything is recorded. What to know:

- **Each trial sees only its own GPUs**, and a trial that reserves none sees
  none. A GPU device setting on the estimator, in the search space or in
  `param_defaults` (XGBoost's or the skorch recipe's `device="cuda"`,
  LightGBM's `device_type="gpu"`) without a `gpu` reservation fails `fit`.
- **An unset device is resolved to the GPU** for XGBoost, the skorch recipe
  and any estimator with a `device_params` method (see "Step adapters"), on
  the trial's internal clone only. Keras uses the GPU it sees. An explicit
  setting such as `device="cpu"` wins; an ordinal such as `cuda:1` counts
  the trial's own GPUs, not the machine's. LightGBM trains on CPU, and a
  model never spreads over several GPUs.
- **Sharing a GPU does not isolate memory.** A fraction only decides how many
  trials Ray places on a GPU, so trials can run each other out of memory;
  the share is yours to judge. torch keeps freed memory cached; JAX
  preallocates about 75% of the GPU unless
  `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **The cluster must provide the GPUs**: nodes that advertise them to Ray
  (automatic with `ray start`), NVIDIA drivers, and CUDA builds of the
  libraries on every worker. The `torch` extra here installs CPU wheels;
  `torch-cuda` installs CUDA ones instead (the two cannot be combined).
- **Check where trials trained.** Each child run records its devices in the
  `hpo.devices` tag, with an `hpo.device_warning` tag when a trial reserved a
  GPU but trained on CPU.
- **Models trained on the driver** (the best-estimator refit and `promote`'s
  refits) use a GPU when the driver sees one and CPU otherwise, replacing an
  explicit GPU setting with a warning. This covers the estimators whose
  device is resolved, as above; others train on the driver exactly as
  configured. The parent run records which as
  `refit_device` and `promotion_refit_device` (`cuda`, `cpu`, or `none` when
  nothing was resolved). GPU and CPU training can differ slightly through
  rounding. Parameters and the registered config never change, but the device
  a fitted model's weights are on is unspecified: convert the artifact (to
  ONNX, for example) for deployment.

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

**Threads: pitfalls.** Trials never default to all cores. Each trial
process sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS`
to its CPU reservation *before* the estimator is loaded, so libraries that
size their pools at import (torch reads `OMP_NUM_THREADS` for its intra-op
pool) come up inside the reservation; trial actors are never reused, so no
trial inherits an earlier trial's already-imported libraries. Each trial's
native thread pools (OpenMP, BLAS) are additionally limited to the
reservation for the fit, and every trial reports its effective thread
counts (per library, plus torch when loaded) on its child run — with a
warning tag when a count exceeds the reservation. What to watch:

- **Explicit settings always win.** A thread count you set on the
  estimator (LightGBM's or XGBoost's `n_jobs`, `torch.set_num_threads`)
  overrides the reservation. Only an *unset* `n_jobs` is resolved to the
  trial's CPU count — on the trial's internal clone only, so the recorded
  config and `best_estimator_` keep your value. Other joblib-style `n_jobs`
  parameters are yours to size — keep them at or below the trial's `cpu`.
- **TensorFlow ignores the thread environment.** Its runtime spawns
  thread pools that `OMP_NUM_THREADS` does not constrain, so a Keras model
  on the TensorFlow backend can overshoot the reservation (the
  over-reservation warning makes this visible). Prefer the torch or JAX
  Keras backend when trials share a node.
- **DataLoader workers count against the reservation.** PyTorch
  `DataLoader` processes are separate workers, not pool threads: with
  `num_workers=k` and a 2-CPU trial you are oversubscribing. Keep workers
  at 0 within trials, or reserve the CPUs the workers need.
- **Refits on the driver are unlimited.** The best-estimator refit after
  `fit` and the champion/challenger refits in `promote` train one model at
  a time with no limit, using the whole driver machine — by design, but
  worth remembering when the driver also hosts concurrent trials.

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
outcomes, best validation score, test scores, promotion decision). With no
environment set, the walkthrough writes a fresh tracking store and registry
to `./demo_runs/`:

```bash
uv run mlflow ui --backend-store-uri sqlite:///$PWD/demo_runs/mlflow.db
```

The demo script also shows the sliding-window preprocessing example (off by
default): pass `sliding_window_months=6` to keep only the most recent 6
months before splitting.

### External targets, flags and namespaces

The demo takes its targets from the same environment variables the search
honors — nothing in the demo code names a platform:

- `MLFLOW_TRACKING_URI`: the tracking store. When set, existing data is
  never deleted; when unset, a fresh local SQLite store is created as above.
- `RAY_STORAGE`: where Ray Tune writes per-trial results (e.g.
  `s3://ray-results/hpo`).
- `RAY_ADDRESS`: the Ray cluster trials run on; unset starts a local
  instance.

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
RAY_STORAGE=s3://ray-results/hpo \
AWS_ENDPOINT_URL=http://127.0.0.1:8333 \
uv run python demo/run_demo.py --namespace myrun
```

Trial settings are flags: `--n-trials` (trial budget), `--step-budget`
(ASHA step budget), `--max-concurrent-trials` and `--cpus-per-trial` (e.g.
`--max-concurrent-trials 2 --cpus-per-trial 2` fills two 2-CPU workers).
Unset flags keep the defaults.

Every run has a **namespace** (`--namespace`, generated and printed when
omitted; letters, digits, `_`, `.`, `-` only) that names its experiment
(`bike_sharing_<namespace>`) and registered model
(`bike_sharing_champion_<namespace>`), so walkthrough runs sharing one
tracking store never see each other's sessions or champions.

`--session N` runs a single session (1–4) instead of the whole walkthrough,
finding its parent sessions in the tracking store by namespace — this is how
the walkthrough runs as separate jobs on a cluster:

```bash
for n in 1 2 3 4; do
  MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
  uv run python demo/run_demo.py --session $n --namespace myrun
done
```

Each parent must resolve to exactly one finished session of that namespace;
a missing or duplicated parent fails before anything is fitted.

## Running on external platforms

The cluster, the object store and the tracking server are external targets:
the library and the demo reach them only through the search parameters and
environment variables described above, and everything platform-specific
lives under `deploy/` (never under `src/`). A **profile** — a set of
environment variables — describes one target, so switching platforms is a
configuration change, never a code change.

### The local distributed test environment

`deploy/kind/` brings up a realistic stand-in for a real deployment on one
machine with Docker: a [kind](https://kind.sigs.k8s.io/) (Kubernetes-in-
Docker) cluster with the [KubeRay](https://ray-project.github.io/kuberay/)
operator (KubeRay is also how Kubeflow runs Ray), an S3-API object store,
Postgres, and an MLflow tracking server whose metadata is in Postgres and
whose artifacts are served from the object store. Needs `docker`, `kind`,
`kubectl` and `helm`:

```bash
deploy/kind/up.sh    # safe to re-run; deploy/kind/down.sh removes everything
```

Two committed profiles describe it (their credentials are throwaway and
exist only inside the loopback-only cluster):

- `deploy/profiles/kind.cluster.env` — in-cluster endpoints; `up.sh` turns
  it into the ConfigMap and Secret the pods run with.
- `deploy/profiles/kind.host.env` — loopback endpoints
  (`http://127.0.0.1:5000` for MLflow, `:8333` for the object store), for
  running the walkthrough or the `k8s` tests from the host.

The driver and every Ray node run one image (`deploy/image/Dockerfile`)
built from `uv.lock`, with the demo dataset baked in, so no pod needs
internet access. Each session runs as a **RayJob with its own RayCluster**
(`deploy/kind/submit.py`), so sessions share state only through the
tracking server and the object store — exactly like independent scheduled
runs. Only the Ray **head** (the driver, which syncs trial directories) and
the **MLflow server** are started with object-store credentials; worker pods
are not. This is not credential isolation: Ray Tune copies the driver's
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and session-token variables
into the runtime environment of every trial actor (Ray 2.60.1,
`ray/tune/execution/class_cache.py`), so trial processes on workers receive
the head's credentials. Give the driver a key scoped to the buckets the
sessions use.

Run the walkthrough against its services from the host — tracking and
trial results go to the cluster's MLflow server and object store, but the
trials run in a local Ray instance on the host (the host profile sets no
`RAY_ADDRESS`):

```bash
set -a; . deploy/profiles/kind.host.env; set +a
uv run python demo/run_demo.py --namespace myrun \
  --max-concurrent-trials 2 --cpus-per-trial 2
```

or, to run the trials on the cluster's Ray workers, as four separate
RayJobs (one session per cluster):

```bash
for n in 1 2 3 4; do
  uv run python deploy/kind/submit.py --name hpo-myrun-s$n \
    --session $n --namespace myrun --n-trials 4 --step-budget 20 || break
done
```

The `k8s`-marked tests (`uv run pytest -m k8s`) run the walkthrough this
way and force two jobs to promote the same model at once; they are skipped
when the environment is not up (with `K8S_REQUIRE_ENVIRONMENT=1` they fail
instead). `.github/workflows/k8s.yml` runs them, in that strict mode, on a
manually triggered GitHub Actions job.

**GPU trials on Kubernetes.** On a Linux machine with NVIDIA GPUs,
`deploy/kind/up.sh --gpu` brings up the same environment with the GPUs
schedulable (`nvidia.com/gpu`, through NVIDIA's device plugin) and CUDA
builds in the project image. Each worker pod reserves whole GPUs, KubeRay
advertises them to Ray, and `resources_per_trial` divides them among trials.
The `k8s` suite then also runs `tests/k8s/test_gpu_cluster.py`: whole-GPU
XGBoost and skorch trials and half-GPU XGBoost trials on two GPU workers,
with the refits on a head that has no GPU. It needs two GPUs and is skipped
without them (with `K8S_REQUIRE_GPU=1` it fails instead). Allow about 80 GB
of free disk.

The host needs the NVIDIA driver and Container Toolkit, and this one-time
setup, since a kind node can only get GPUs through Docker's default runtime:

```bash
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo nvidia-ctk config --in-place \
  --set accept-nvidia-visible-devices-as-volume-mounts=true
sudo systemctl restart docker    # restarts running containers
```

GitHub's free runners have no GPU, so run these before pushing. From any
machine that can `ssh` to a GPU host, this copies the working tree there,
runs the `gpu` and `k8s` tests, and removes the cluster:

```bash
deploy/kind/test-remote.sh user@gpu-host    # KEEP=1 leaves the cluster up
```

### Swapping platforms

Nothing above is specific to kind:

- **Bare-metal Ray**: copy `deploy/profiles/bare-metal.env.example` to
  your own (git-ignored) profile with your endpoints and credentials. A Ray
  job inherits the environment of the Ray processes, not of the shell that
  runs `ray job submit`, so load the profile where the cluster starts —
  the whole profile on the head (it runs the driver), the profile without
  the two `AWS_*` credential variables on workers, as in the RayJob — then
  submit the same entrypoint the RayJob uses. Leaving the keys off the
  workers does not keep them off: Ray Tune forwards the head's `AWS_*`
  credentials to every trial actor, wherever it runs (see above), so scope
  the key to the sessions' buckets:

  ```bash
  # on the head node
  set -a; . deploy/profiles/bare-metal.env; set +a
  ray start --head
  # on each worker node: the profile minus AWS_ACCESS_KEY_ID and
  # AWS_SECRET_ACCESS_KEY, then
  ray start --address=<head>:6379
  # from anywhere
  ray job submit --address http://<head>:8265 -- \
    python -m demo.run_demo --session 1 --namespace myrun
  ```
- **AWS S3 or another S3-API store**: drop `AWS_ENDPOINT_URL` from the
  profile (AWS) or point it at your service, and put the real credentials
  in the standard AWS variables. Against the local environment, replacing
  the object store is one overlay (`deploy/kind/objectstore/`) plus the
  endpoint in the two profiles — the Service name `objectstore` and every
  bucket stay the same.
- **A production MLflow server**: any server the `MLFLOW_TRACKING_URI`
  reaches; with `--serve-artifacts` clients need no object-store
  credentials for artifacts.

The promotion concurrency contract (see "Promotion") applies to all of
these: serialize promotions of one model in your scheduler. The re-check
is only a safety net — a race it detects fails loudly instead of silently
replacing a newer champion, but two promotions can still both pass it in
the few milliseconds before the alias update.

## Migrating from the CLI template

**From `HPOSearchCV`** (removed, with no alias): a single validation split
with pruning maps to `HoldoutSearch` (`cv=PredefinedSplit(...)` becomes
`validation=PredefinedSplit(...)`; `enable_pruning=True` is now the
default); multi-fold cross-validation with `enable_pruning=False` maps to
`CVSearch` (`cv=` unchanged).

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
uv run pytest                 # fast tests only (seconds, no Ray searches)
uv run pytest -m "not k8s and not gpu"    # everything CI runs, slow integration tests included
uv run pytest -m gpu          # real-device tests, on a machine with an NVIDIA GPU
deploy/kind/test-remote.sh user@gpu-host  # gpu and k8s tests on a remote GPU host
```

Tests that run real Ray Tune searches, demo sessions or a simulated cluster
are marked `slow` and skipped by a plain `uv run pytest`. The `gpu` tests
need CUDA builds: `uv sync --extra torch-cuda --extra xgboost --extra keras`.

The demo tests use the cached dataset in `demo/data/` when it exists and
download it otherwise. On a clean checkout with no network they are skipped,
not failed.

## License

MIT, see [LICENSE](LICENSE).
