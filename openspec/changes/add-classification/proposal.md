# Proposal

## Why

The template only tunes regression models: the metrics, test scoring and LightGBM's objective all assume a continuous target. Many of the same users have classification problems (churn, defect detection, multi-class labeling) with the same needs: honest held-out comparison, warm starts across data refreshes, and stratified validation. The groundwork is in place. Validation split and CV objects (`add-holdout-and-validation-strategies`) already receive the target, so `StratifiedShuffleSplit` and `StratifiedKFold` work, and models are pluggable (`add-model-adapters`). What's missing is the task itself.

## What Changes

- **Task type.** A new `task` user-config field: `regression` (the default; unchanged) or `classification`. Binary vs. multiclass follows from the class count.
- **Declared classes.** An optional `classes` list fixes the label set and its encoding order. When omitted, the classes are the sorted distinct target values of the snapshot. Labels are encoded to `0..k-1` in that order for training. A target value outside the declared classes fails the session before any trial runs.
- **Classification metrics:** `log_loss`, `roc_auc` (binary; one-vs-rest macro average for multiclass), `accuracy`, `f1` (binary; macro average for multiclass), and `balanced_accuracy`.
  - The configured direction must match the metric's natural direction (`log_loss` minimize, the others maximize), or the session is rejected.
  - Probability metrics use the model's probabilities. Label metrics use the model's own class predictions: the most probable class for built-in LightGBM (binary threshold 0.5), and whatever the estimator predicts for scikit-learn models, so threshold wrappers take effect.
- **Models:**
  - The LightGBM adapter sets `objective` (`binary`/`multiclass`) and `num_class` from the task. It scores each step with the template's own scorer, so validation and test use one definition of every metric.
  - The scikit-learn adapter fits on the original labels, so registered pipelines predict real labels. It requires `predict_proba` for probability metrics, and aligns probability columns to the full class list (via `classes_`) even when a fold lacks a class.
  - The adapter contract gains `predict_proba` for classification.
- **Calibration and threshold tuning inside pipelines.** No template settings are needed: the final pipeline stage can be `CalibratedClassifierCV(...)`, `FixedThresholdClassifier(...)` (with `model__threshold` searchable) or `TunedThresholdClassifierCV(...)`, and its nested parameters are tunable like any other. The README gives recipes, including how to avoid nested CV: a single outer split with calibration's internal CV, or a searched fixed threshold instead of `TunedThresholdClassifierCV`.
- The scikit-learn floor rises to `>=1.5` (threshold classifiers).
- **Pre-trial checks** for metrics that need both classes present (e.g. `roc_auc`): every validation fold and the test set must contain at least two classes. Otherwise the session fails before any trial runs, naming the set.
- **Stratified partial holdout.** A partial holdout (`fraction`) can be stratified by class. It still selects deterministically from row contents, but by rank within each class, so each class contributes its fraction exactly (rounded).
- **Identity and recording:**
  - The task and the class list become part of the model identity, so switching tasks or class sets uses the existing force-fresh and not-runnable rules.
  - The class list is part of the data version.
  - Champion versions record the class list. Registered scikit-learn models already predict original labels; for LightGBM the list decodes the booster's class indices.
- Regression configs and results are unchanged.

## Capabilities

### New Capabilities
- `classification-tasks`: the task setting, class declaration and encoding, classification metrics and direction checks, probability handling in models, pre-trial class-presence checks, stratified partial holdout, and what is recorded (identity, data version, class list on versions).

### Modified Capabilities
<!-- None in openspec/specs/: the requirements this change builds on (model identity, partial holdout, validation strategies) are introduced by add-model-adapters and add-holdout-and-validation-strategies, which must be archived first; this change adds requirements rather than rewriting theirs. -->

## Impact

- `src/hpo_template/config.py`: `task`, `classes`; metric/direction validation per task.
- `src/hpo_template/promotion.py`: `score_metric` grows classification scorers taking probabilities; label decoding info on versions.
- `src/hpo_template/models/base.py`, `models/lightgbm.py`, `models/sklearn.py`: `predict_proba`, objective/`num_class`, per-step scoring through the shared scorer, column alignment.
- `src/hpo_template/data.py`: label encoding, class checks, stratified partial holdout, class list in the v2 data version.
- `src/hpo_template/tracking.py`, `session.py`: identity and recording.
- Depends on `add-model-adapters` and `add-holdout-and-validation-strategies`; order: storage → resources → models → holdout → classification.
- `pyproject.toml`/`uv.lock`: `scikit-learn>=1.5,<2`.
- `user_config.py`, `README.md` ("Classification" section with calibration and threshold recipes), tests; a synthetic binary and multiclass example.
