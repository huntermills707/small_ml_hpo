# Proposal

## Why

`HPOSearchCV` names the one protocol that turns off ASHA pruning, a defining feature of the template. The template runs ASHA on a single validation split, so the main path today means building a `PredefinedSplit` by hand and setting `enable_pruning=True`. Combining pruning with multi-fold CV is accepted at construction and then rejected at `fit`. The "HPO" prefix is also redundant inside the `hpo_template` package. The package is pre-1.0 (0.1.0) with no API stability promise, and it still presents as a template, so now is the time to fix the shape rather than add aliases.

## What Changes

- **BREAKING**: Remove `HPOSearchCV`. No alias and no deprecation shim.
- Add `HoldoutSearch`: scores every trial on one train/validation split.
  - It takes `validation=` in place of `cv=`. The value is a fraction of trailing rows (default `0.2`), a splitter yielding exactly one split, or an iterable holding exactly one train/validation index pair.
  - Pruning is on by default (`enable_pruning=True`). It owns the ASHA parameters `max_iter`, `grace_period` and `reduction_factor`.
  - `enable_pruning=False` stays available for estimators that cannot train step by step.
  - A fraction never shuffles or stratifies, and combining it with `groups` is an error. Integers, booleans and `None` are rejected so that `validation=5` can never mean 5 folds.
- Add `CVSearch`: scores every trial as the mean over the folds of `cv=`, which accepts everything scikit-learn's `check_cv` accepts.
  - It has no pruning parameters at all, so the "pruning with multi-fold CV" error can no longer happen.
- Both classes share one private base. It holds sessions and modes, parents, seeds, tracking, scoring, refit, results, test scoring, promotion, summary and the cluster/storage parameters. Behaviour that is not about validation or pruning is unchanged.
- The tracking parent run records which protocol a session used. ASHA parameters are recorded for every holdout session and never for CV sessions. Sessions of either protocol can parent sessions of the other.
- Update the README quickstart and examples, the demo configuration and the tests to the new classes. The quickstart no longer builds a `PredefinedSplit`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `search-estimator`:
  - Construction now offers two search classes instead of one.
  - The cross-validation requirement becomes a CV-search requirement plus a new holdout-validation requirement.
  - Pruning parameters exist only on the holdout search.
  - A new requirement specifies the holdout search's results (one split column, best-step score under pruning).
- `stepwise-training`: "Pruning requires step-wise training" no longer has a multi-fold failure case. That combination can't be expressed. Pruning is on by default for the holdout search.
- `hpo-modes`: "Pruning by mode" and "Pruning schedule" now refer to the holdout search, which owns pruning and its schedule.
- `experiment-tracking`: adds a requirement that the parent run records the validation protocol, with pruning settings recorded only for holdout sessions, and a requirement that parents work across protocols.

## Impact

- Code:
  - `src/hpo_template/search.py`: split into a base class and two subclasses.
  - `src/hpo_template/__init__.py`: exports.
  - `src/hpo_template/tracking.py`: the parent-run info and logged params; `max_iter` becomes optional in the trial-row builders.
  - `src/hpo_template/tuning.py`: `max_iter` becomes optional in `run_tuning`, `build_scheduler` and `TrialRecorder.outcome`.
  - `src/hpo_template/promotion.py`: the champion probe reads the budget recorded at `fit` instead of `search.max_iter`.
- Demo: `demo/demo_config.py` builds a `HoldoutSearch` and passes its `PredefinedSplit` as `validation=`. `SessionData.cv` is renamed `validation`.
- Docs: every README section that constructs or describes the search: Quickstart, Run modes, Cross-validation and scoring, StepwisePipeline and pruning, Classification, Data provenance, Promotion, Tracking, Shared storage, Concurrency and clusters. Plus an `HPOSearchCV` mapping under Migrating.
- Tests: `tests/conftest.py` (the `in_process_tuning` double learns step-wise trials), `tests/test_search.py`, `tests/test_tracking.py`, `tests/test_promotion.py`, `tests/test_readme.py`, `tests/test_demo.py`, and any other tests that construct the search.
- Archived openspec changes are left as written.
- No dependency changes.
