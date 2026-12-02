# Tasks

## 1. Metrics and configuration

- [ ] 1.1 Move scoring into `src/hpo_template/metrics.py` with the metric table (task, direction, needs_proba, needs_two_classes, fn), keeping the regression scorers byte-identical and adding `log_loss`, `roc_auc` (ovr macro), `accuracy`, `f1` (binary or macro) and `balanced_accuracy`, all with `labels=range(k)`; verify with unit tests per metric for binary and 3-class inputs, including a set missing a class
- [ ] 1.2 Add `task` and `classes` to `UserConfig`, with the task-specific metric check, the direction check, and the `classes` rules (≥ 2 unique, rejected under regression); verify with `tests/test_config.py` cases: unknown task, `rmse` under classification, maximized `log_loss`, one-class list
- [ ] 1.3 Extend `assert_scorable` to take the task and run it with the direction check before anything is recorded; verify with a session test that a rejected config leaves no experiment

## 2. Data: encoding, checks, stratified holdout

- [ ] 2.1 Resolve the class list after the hook (declared, else sorted unique), reject undeclared values (naming them), and encode the target in every partition; carry `task`/`classes` on `PreparedData`; verify with tests for declared order → codes, the undeclared-value error, and derived ordering
- [ ] 2.2 Add task and classes to the v2 data-version header for classification (regression paths untouched); verify that the regression golden tests still pass and that adding a class to the list changes the version on identical rows
- [ ] 2.3 Add the pre-trial two-class checks for `needs_two_classes` metrics on every validation fold and the test set; verify with tests whose errors name "test" and a fold index
- [ ] 2.4 Add `stratify=True` to partial holdouts (classification only): per-class ranking by the salted row hash, taking `round(fraction × n_c)` rows; verify with a test of 10 `defect` / 990 `ok` rows at fraction 0.5 → 5/495, stable under shuffled loader order, and rejected under regression

## 3. Models

- [ ] 3.1 Add `predict_proba` to the adapter contract (required under classification, checked at load) and a shared `score(...)` helper: probability metrics use `predict_proba`, label metrics use the adapter's `predict` mapped to class indices; verify with `check_model` tests for a classifier lacking `predict_proba`, and a scoring test where `predict` disagrees with the probability argmax (the label metric follows `predict`)
- [ ] 3.2 LightGBM adapter: objective/`num_class` from the task, a conflict check against `fixed_params`, `metric="None"` + `feval` via the shared scorer in the step loop, direction-aware best step and early stopping, and `predict_proba` shaping; verify with tests that a binary and a 3-class session's per-step scores equal the shared scorer applied to `booster.predict` at that step, and that the regression equivalence test still passes
- [ ] 3.3 Scikit-learn adapter: fit on original labels, `predict_proba` column alignment via `classes_` against the class list, `predict` mapped to indices for scoring, and the load-time probability check; verify with a test on a fold lacking class `mid` (3 columns, zeros there), a `LinearSVC` pipeline rejected for `log_loss`, and a registered pipeline that predicts `"no"`/`"yes"` after loading
- [ ] 3.4 Raise `scikit-learn` to `>=1.5,<2` in `pyproject.toml` and update `uv.lock`; verify that `uv sync --locked` succeeds
- [ ] 3.5 Verify calibration and threshold wrappers end to end: a pipeline ending in `FixedThresholdClassifier` with `model__threshold` searched (F1 changes with the threshold; the champion config records it), and one ending in `CalibratedClassifierCV(RandomForestClassifier(), cv=3, method="sigmoid")` with `model__estimator__max_depth` searched under a single outer split (log loss from calibrated probabilities); both pass the parameter-name check

## 4. Identity, promotion and recording

- [ ] 4.1 Append task and classes to the model identity (regression unchanged) so the existing force-fresh/runnability rules apply; verify with session tests: a class added between warm sessions → fresh with a "model change" reason; a champion from a different class list is not runnable
- [ ] 4.2 Score the promotion test comparison through the shared helper, and tag versions and parent runs with `task` and `classes`; verify with a promotion test on a binary task (decision, scores, and tags readable), plus decoding a loaded LightGBM champion's class index through the `classes` tag
- [ ] 4.3 Verify end to end: a binary LightGBM session with `StratifiedKFold` and a stratified partial holdout, and a 3-class scikit-learn pipeline session, each fresh then warm on a synthetic frame; then run `uv run pytest -q` and the demo (regression, unchanged)

## 5. Documentation

- [ ] 5.1 Add a README "Classification" section (task/classes, metric table with directions, the positive-class convention, class weights through model params, calibration and threshold recipes with the nested-CV guidance, stratified holdout and `StratifiedKFold`, decoding the champion via the `classes` tag) and commented examples in `user_config.py`; verify the README binary example config loads via `load_user_config` and runs a 2-trial fresh session in a test
