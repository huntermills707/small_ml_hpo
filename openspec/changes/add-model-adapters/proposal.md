# Proposal

## Why

The template only tunes LightGBM: the trainable, ASHA's step budget, promotion's training length and refit, and model logging all call LightGBM directly. Users want to tune their own models, especially scikit-learn pipelines, where preprocessing and estimator hyperparameters are searched together. Not every model trains in steps, so pruning has to depend on what the model can do rather than be assumed.

## What Changes

- **Model adapter interface.** A small, documented contract a model implements:
  - **required:** `fit`, `predict`, `save_model`;
  - **optional:** `fit_steps`, which trains step by step and yields a validation score per step;
  - **optional:** a thread-count hook.
- **Pruning from capability.** An adapter with `fit_steps` is prunable: each step is reported, ASHA prunes in `fresh`/`warm`, and the best step sets the refit's training length. An adapter without it is fitted once, reports once, and is never pruned (FIFO in every mode). Pruning is switched on or off by adding or removing that one method.
- **LightGBM stays the default.** It is reimplemented as the reference prunable adapter. It trains step by step with the Booster API and its own early stopping, and is the documented worked example of `fit_steps`. Existing configs (`fixed_params`, `num_boost_round`, `early_stopping_rounds` at top level) keep working unchanged.
- **Scikit-learn adapter.** It takes any estimator, including a `Pipeline` the user builds (preprocessing is the user's responsibility):
  - the search space addresses pipeline parameters with scikit-learn's `step__param` names;
  - whole steps can be swapped by name (e.g. `scaler ∈ {standard, none}`) through a name→object map, so configs stay JSON-serializable for seeds and trials tables;
  - each trial clones the estimator;
  - validation scores use the session metric through the template's scorers.
- **Model identity.** Each session and each champion version records the model's identity. Switching models between sessions is treated like an incompatible search space: a warm session falls back to fresh, a greedy session fails, and a champion trained as a different model kind is not runnable.
- **Thread count.** The per-trial CPU count from `configure-trial-resources` reaches the model through the adapter's thread hook (`num_threads` for LightGBM, `n_jobs` for scikit-learn components).
- Not in this change: classification (a separate `add-classification` change), and conditional search spaces beyond skipping parameters of a step that has been swapped out.

## Capabilities

### New Capabilities
- `model-adapters`: the adapter contract; the built-in LightGBM and scikit-learn adapters; pipelines and step swapping; how pruning is enabled; thread hook; model identity and validation scoring for non-LightGBM models.

### Modified Capabilities
- `hpo-modes`: "Pruning by mode". Pruning in `fresh`/`warm` applies only to models that report step-wise scores; other models are never pruned.
- `model-promotion`:
  - "Refit on the current snapshot": a training length is determined only for step-wise models.
  - "Champion config must be runnable": a champion trained with a different model identity is not runnable.
- `search-space-compatibility`: a parent session that used a different model identity forces a fresh start.

## Impact

- New `src/hpo_template/models/` (`base.py` protocol and helpers, `lightgbm.py`, `sklearn.py`).
- `src/hpo_template/trainable.py`: one generic trial function driving `fit_steps` or `fit`. The `SystemExit` handling moves here.
- `src/hpo_template/tuning.py`: scheduler choice from adapter capability; ASHA `max_t` from the adapter's `max_steps`.
- `src/hpo_template/promotion.py`: training length and refit through the adapter; model saving through `save_model`; a model identity tag on versions.
- `src/hpo_template/config.py`: optional `model` field (legacy LightGBM fields map to the default adapter); metric checks for non-LightGBM models.
- `src/hpo_template/space.py`, `session.py`, `tracking.py`: model identity in compatibility and recording.
- Order (storage → resources → models → holdout → classification): after `configure-trial-resources` (its LightGBM thread setting moves into the hook) and before `add-holdout-and-validation-strategies` (its cross-validation runs through the adapter).
- `user_config.py`, `README.md` (an "Using your own model" section), tests; an example scikit-learn pipeline config.
