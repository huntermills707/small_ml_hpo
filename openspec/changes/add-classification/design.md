# Design

## Context

- Today's scoring:
  - `promotion.score_metric` supports `rmse`, `mae`/`l1`, `mse`/`l2` and `r2` on point predictions, and `assert_scorable` gates the session metric against that list.
  - The LightGBM trainable uses the metric name verbatim as LightGBM's eval metric.
- After `add-model-adapters`:
  - LightGBM runs as an explicit Booster step loop (`update()`, then `eval_valid()`).
  - Non-LightGBM validation scores already go through `score_metric`.
  - Model identity drives force-fresh and champion runnability.
- After `add-holdout-and-validation-strategies`:
  - split and CV objects receive `y`, so `StratifiedShuffleSplit` (as a `Split`) and `StratifiedKFold` (as `CrossValidation`) work unchanged;
  - partial holdouts select rows by content hash;
  - non-legacy configurations use the v2 data version, with a JSON header.
- Checked against the installed LightGBM: a custom `feval` passed to `Booster.eval_valid` receives **probabilities**, shaped `(n,)` for binary and `(n, k)` for multiclass under the built-in objectives. That lets the step loop score with our own scorer.

## Goals / Non-Goals

**Goals:**
- One definition per metric, shared by validation steps, folds and the test comparison.
- Stable label encoding across sessions, refits and registered models.
- Fail before trials when a set cannot be scored.

**Non-Goals:**
- Multilabel classification, ranking.
- Threshold tuning and calibration as *template settings*. Both are supported as pipeline stages (D10).
- Sample or class weights as template settings. Users can still pass `class_weight`/`is_unbalance` through the model's own parameters or search space.
- A pyfunc wrapper that decodes LightGBM class indices in the registered model. The class list is recorded on the version instead; scikit-learn models predict original labels natively (D6).
- Detecting or forbidding nested CV (an outer CV around an inner-CV meta-estimator). It is documented, not enforced.

## Decisions

**D1. Metric table** (`hpo_template.metrics`, moved out of `promotion.py`): `name → (task, direction, needs_proba, needs_two_classes, fn)`.
- Regression: today's entries, unchanged.
- Classification:
  - `log_loss`: minimize; uses probabilities.
  - `roc_auc`: maximize; uses probabilities; needs two classes. Binary uses the positive-class column; multiclass uses `multi_class="ovr"`, `average="macro"`.
  - `accuracy`: maximize; uses labels.
  - `f1`: maximize; uses labels. Binary, or `average="macro"` for multiclass.
  - `balanced_accuracy`: maximize; uses labels.
- Every scorer receives `labels=range(k)` where sklearn accepts it, so sets missing a class still score.
- Probability metrics take the adapter's aligned `predict_proba`. Label metrics take the adapter's `predict` (encoded class indices), so a threshold wrapper's decision is what gets scored. For LightGBM, `predict` is `argmax` over `[1-p, p]` (binary: `p ≥ 0.5`).
- `assert_scorable(metric, task)` and a direction check run at validation time, before anything is recorded.

**D2. Config.** `task: str = "regression"` and `classes: list | None = None`.
- `classes` must have at least two unique entries when given. It is rejected under `regression`.
- `MetricConfig` is validated against the task's metric set.

**D3. Encoding in `prepare_snapshot`.**
- After the hook, the class list is resolved: the declared list, else `sorted(unique(target))` (with an error for mixed or unorderable types). The undeclared-value check runs at this point.
- The target column is mapped to `int` codes in every partition. `PreparedData` carries `task` and `classes`.
- Data version: classification always uses the v2 hash, with `{"task": "classification", "classes": [...]}` in the header. The hashed contents are the *original* labels, so renaming a class is a content change. Regression's legacy and v2 paths are untouched.

**D4. Adapter contract.** Adds `predict_proba(model, X) -> ndarray (n, k)`, required when `task == "classification"` and checked at load time. Under classification, the scoring path gets class *indices* from `predict` (adapters that train on original labels map them back through the class list). The shared scoring helper `score(model_adapter, fitted, X, y, metric, classes)` picks `predict_proba` or `predict` from the metric table.

**D5. LightGBM adapter.**
- Under classification it sets `objective` = `binary` or `multiclass` and, for multiclass, `num_class = k`. Fixed params that set a different objective or `num_class` are a load-time error.
- The step loop sets `metric="None"` and evaluates with `booster.eval_valid(feval=…)`, where the `feval` wraps the shared scorer: binary `(n,)` preds become `[1-p, p]`.
- The best step and early stopping follow the metric's direction from D1.
- Regression keeps LightGBM's built-in eval metric exactly as today (the `add-model-adapters` equivalence test stays valid).
- `predict_proba` reshapes `booster.predict` output to `(n, k)`.

**D6. Scikit-learn adapter.**
- The adapter is fitted on the **original labels**, not the codes. Registered pipelines therefore predict real labels, and any user stage that inspects labels sees them as-is.
- Load-time check: `hasattr(clone(estimator), "predict_proba")`. Pipelines and meta-estimators expose it only when their final estimator does.
- `predict_proba` aligns columns: build `(n, k)` zeros and scatter `est.predict_proba(X)` into the positions of `est.classes_` in the class list. This handles folds or pools missing a class.
- For scoring, `predict` results are mapped to indices through the class list. A predicted label not in the list cannot occur, because training labels come from the list.

**D7. Pre-trial class checks** (in `prepare_snapshot`, after folds exist):
- With a `needs_two_classes` metric, every fold's validation side and the test set must have at least two distinct classes. The error names the fold index or "test".
- Any classification metric needs a non-empty training side of every fold (already checked by the holdout change).

**D8. Stratified partial holdout.** `fraction` plus `stratify=True` on any holdout, valid only under classification. The declared new rows are grouped by encoded class. Within each class, rows are ranked by the same salted row hash used for unstratified selection, and the first `round(fraction × n_c)` go to test. This is deterministic from contents, the class list and the fraction. The `stratify` flag and the class list enter the holdout description, and so the data version.

**D10. Calibration and threshold tuning as pipeline stages.** No template code beyond D1/D4/D6 is needed: `CalibratedClassifierCV`, `FixedThresholdClassifier` and `TunedThresholdClassifierCV` are ordinary estimators. Their nested parameters (`model__estimator__max_depth`, `model__threshold`, `model__method`) pass the existing `get_params(deep=True)` check from `add-model-adapters`. Under D1 + D4, label metrics see the wrapper's threshold and probability metrics see calibrated probabilities. The scikit-learn floor rises to `>=1.5`, the first release with the threshold classifiers (1.9.1 is installed today).

The README recipes, as guidance only:
- **Calibration:** pair `CalibratedClassifierCV(cv=3, method="sigmoid")` with a single outer split (`validation = Split(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=0))`, or `TemporalWindow`) rather than `CrossValidation`. That costs about 3–4 fits per trial instead of `k_out × k_in`. The inner CV is still needed, because the calibrator must be fitted on predictions the classifier did not train on. Prefer `sigmoid` when calibration folds are small (rough guide: fewer than ~1,000 rows); `isotonic` overfits small sets.
- **Thresholds:** prefer `FixedThresholdClassifier` with `model__threshold` in the search space. The outer validation then tunes it like any hyperparameter, with no inner CV. `TunedThresholdClassifierCV` adds its own inner CV and is for users who do not want the threshold searched.
- **Pruning:** both wrappers go through the single-fit scikit-learn adapter, so they are never pruned.

**D9. Identity and recording.**
- The model identity becomes `<adapter identity>|task=classification|classes=<canonical JSON>`. Regression identities are unchanged, so existing sessions stay compatible.
- Parent runs log the params `task` and `classes`. Versions gain the tags `task` and `classes`.

## Risks / Trade-offs

- [The custom `feval` scores every step in Python, slower than built-in metrics] → Small-data template: one vectorized scorer call per step on the validation rows. Documented. Regression keeps the built-in path.
- [`roc_auc`/`log_loss` are undefined or unstable on tiny or degenerate folds] → D7 fails early for two-class presence. `log_loss` gets `labels=` and clips probabilities (sklearn's handling).
- [Derived class lists shift when a new label appears, which forces fresh and changes the data version] → Intended, and documented. Declare `classes` to keep encoding stable when a label is expected but absent from a snapshot.
- [Binary probability convention: positive = second class in the list] → Documented. Users who care which class is "positive" for `f1`/`roc_auc` declare `classes` in that order. Threshold wrappers use scikit-learn's own `pos_label` handling; the README notes that it should agree with the declared order.
- [Nested CV (outer CV × inner calibration or threshold CV) is slow and thins the calibration sets] → Documented recipes (D10); not enforced.
- [A stratified holdout rounds a tiny class to zero test rows] → Allowed, but D7 catches it when the metric needs two classes. The recorded test row count per class makes it visible.

## Migration Plan

None for regression users: `task` defaults to `regression`, and identities, data versions and metrics are unchanged. The README adds a "Classification" section with:
- a binary example using `StratifiedKFold` and a stratified partial holdout;
- a multiclass example with declared `classes`;
- calibration and threshold recipes (D10);
- how to decode the champion's output with the version's `classes` tag.
