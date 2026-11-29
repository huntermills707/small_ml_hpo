# hpo-template

A small-data MLOps template for hyperparameter optimization with **Ray Tune +
Optuna (TPE + ASHA) + MLflow**, using **LightGBM** on tabular data. Models and
data are small enough that no sharding or distributed training is needed.

The template carries good *configurations* (not model weights) forward across
data refreshes, keeps scores honest when the data changes underneath them, and
promotes a new model only when it beats the current champion on data the search
never saw.

## Run modes

Each session runs in exactly one mode:

| Mode | What it does |
|---|---|
| `fresh` | A new search: `m` random trials, then guided (TPE) search, up to the trial budget. |
| `warm` | The best `n` configs from the parent sessions you name are re-evaluated first on the current data, then `m` random trials, then guided search. ASHA-pruned. |
| `greedy` | No search: exactly the best `n` configs from the parent sessions, retrained on the current data. FIFO, never pruned. |

Every session ends with champion/challenger promotion: the best new config and
the current champion are refit on the current snapshot and compared on a
held-out test set; the winner is registered as a new model version carrying
the `champion` alias.

## Quickstart

```bash
uv sync
uv run hpo run --mode fresh --m 4 --budget 12 --label run-1
```

The default `user_config.py` uses a small synthetic dataset so this works out
of the box. State lives in a local SQLite store (`./mlruns/mlflow.db`,
created on first run); inspect it with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///$PWD/mlruns/mlflow.db
```

Then re-use what the search learned:

```bash
# find the parent run id of the first session, then:
uv run hpo run --mode warm --parents <run-id> --n 3 --m 2 --budget 12 --label run-2 --seed 2
uv run hpo run --mode greedy --parents <run-id> --n 3 --label run-3 --seed 3
```

Use a different `--seed` per session: with the same seed, the random startup
trials repeat the identical random stream, and with bad luck can re-propose a
seed config as a "random" trial.

## How a session works

1. The **loader** returns the current data snapshot (a full replacement, never
   an increment); an optional **hook** preprocesses it.
2. The snapshot is split by the time column into train / validation / test,
   and a content-derived **data version** (a SHA-256 over the split contents
   and split config) identifies exactly what was trained on. Scores are only
   ever compared within one data version.
3. For `warm`/`greedy`, the named **parent sessions** are loaded from their
   `trials.jsonl` tables. Candidates are ranked *within* each parent session
   (percentiles, never raw scores), discounted by age (`gamma^age`), merged,
   de-duplicated, filtered against the current search space, and cut to `n`.
4. Trials train LightGBM from scratch, reporting the validation metric every
   boosting round; ASHA prunes poor trials in `fresh`/`warm` (greedy never
   prunes). Every trial is a child run nested under the session's parent run.
5. **Promotion**: the challenger (best completed trial) and the champion are
   refit on train+validation, scored on the held-out test set, and the winner
   becomes a new registered version with the `champion` alias. A retained
   champion still gains a fresh version trained on the current snapshot.

Search-space safety: seeds are dropped when they fall outside the current
bounds (each drop recorded on the parent run); removed hyperparameters (or
type changes) force a fresh start — `warm` falls back to `fresh` and records
why; `greedy` fails. Added hyperparameters follow `--policy defaults` (fill
declared defaults) or `--policy fresh` (force a fresh start).

Changing the space can also strand the champion: if its config no longer
matches the space (a hyperparameter was removed, or one was added without a
usable default), promotion has no baseline to compare against. The session
checks this before running any trials and fails with an error naming the
hyperparameter, so no budget is spent. Pass `--allow-no-baseline` to run
anyway and promote the session's best config with the decision "promoted
without baseline".

## Adapting the template

Edit `user_config.py` — the only file you need to change. Each field:

| Field | What it is |
|---|---|
| `time_col` | Column used for the temporal split: numeric periods or datetimes. It is the split key, not a feature — engineered time features belong in the loader/hook as numeric columns. |
| `target_col` | The column the model predicts. |
| `loader()` | Returns the **complete** current snapshot as one DataFrame, including `time_col` and `target_col`. Replace the synthetic default with your own snapshot query. |
| `hook` | Optional preprocessing applied before splitting; `None` (the default) means the snapshot is used exactly as loaded. An example sliding-window hook is included in `user_config.py` as a comment-style starting point. Must return the full preprocessed snapshot. |
| `split` | `SplitConfig(val_window=..., test_window=...)`: window lengths in the units of `time_col` (ints) or `pd.DateOffset`s. The test set is the most recent window; validation the one before; everything earlier trains. |
| `metric` | `MetricConfig(name=..., direction="minimize"\|"maximize")`. `name` is a LightGBM eval metric; the test-set comparison supports `rmse`, `mae`/`l1`, `mse`/`l2`, `r2`. |
| `fixed_params` | LightGBM parameters fixed for every trial (objective, etc.). Searchable hyperparameters belong in `space`. |
| `num_boost_round` | Maximum boosting rounds per trial; ASHA brackets run up to this. |
| `early_stopping_rounds` | LightGBM's own patience, per trial. |
| `space` | List of `Param(name, kind, low=, high=, choices=, default=)` with kinds `float`, `logfloat`, `int` (bounds inclusive), `categorical`. `default` is optional; declared defaults fill added hyperparameters into seeds under the `defaults` policy. |
| `experiment_name` | MLflow experiment for all sessions of this template instance. |
| `model_name` | Registered model used for promotion. |
| `promotion_margin` | The challenger must beat the champion by **more than** this margin (in metric units) to be promoted. |

Your responsibilities when using `warm`/`greedy`:

- **Choose parent runs deliberately.** Seeds come only from the parent run
  IDs you name; each must be a finished session with a trials table. Name
  sessions that ran on data comparable to today's.
- **Choose `gamma`.** Candidates from the most recent named parent are aged 0,
  the next 1, and so on; effective score is `percentile * gamma^age`. `gamma`
  must be in `(0, 1]`.
- **Declare defaults for new hyperparameters** if you want the `defaults`
  policy to carry old configs forward.
- **Vary `--seed` between sessions** so random startup trials differ.

## Running the demo

The demo simulates monthly full data snapshots from the public Bike Sharing
(hourly) dataset and walks through the three modes plus promotion:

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

Expected output (scores vary slightly by machine):

```
Bike Sharing demo: monthly snapshots, fresh -> warm -> greedy -> warm

=== session 1: fresh on snapshot 6 ===
  session:     <parent-run-id>
  mode:        requested=fresh run=fresh
  data:        version=<sha256> label=snapshot-6
  trials:      12 (seed shortfall=0, dropped=0)
  best val:    42.1234
  test scores: champion=n/a challenger=n/a
  promotion:   first promotion (champion version 1)

=== session 2: warm on snapshot 7 (parents: session 1) ===
  ...
  promotion:   champion retained (champion version 2)

=== session 3: greedy on snapshot 8 (parents: session 2) ===
  ...
  promotion:   champion retained (champion version 3)

=== session 4: warm on snapshot 9 (parents: sessions 2+3, gamma=0.8) ===
  ...
  promotion:   champion retained (champion version 4)
```

The walkthrough writes a fresh tracking store and registry to `./demo_runs/`
(sqlite). Inspect the four parent runs with their nested trial runs, the
`trials.jsonl` table on each parent, and the registered model's versions with
the `champion` alias on the latest:

```bash
uv run mlflow ui --backend-store-uri sqlite:///$PWD/demo_runs/mlflow.db
```

The demo also ships a sliding-window preprocessing hook (off by default). To
keep only the most recent 6 months before splitting, edit `demo/demo_config.py`:

```python
hook = bikes.make_sliding_window_hook(6)
```

## Development

```bash
uv sync
uv run pytest
```

The demo tests use the cached dataset in `demo/data/` when it exists and
download it otherwise. On a clean checkout with no network they are skipped,
not failed.
