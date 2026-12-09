# Tasks

## 1. Internal layers and the shared base

- [x] 1.1 Make `max_iter` optional (`int | None`) in `tuning.run_tuning`, `build_scheduler`, `TrialRecorder.outcome`, `tracking.tag_child_runs` and `tracking.build_trials_rows` (design D5).
  - `None` gives FIFO scheduling.
  - `outcome()` asserts it never compares steps against `None`.
  
  Verify: existing `tests/test_tuning.py` and `tests/test_tracking.py` pass unchanged. A new fast test calls `outcome(None)` on recorders with an explicit outcome, and on one with a Ray error and no report (the pre-fit `set_params` failure path); it gets `completed`/`failed`.
- [x] 1.2 Add `PruningSettings` and make `tracking.ParentRunInfo` carry `protocol` plus optional ASHA fields (design D6).
  - Log `max_iter`/`grace_period`/`reduction_factor` only when not `None`.
  - Always log `enable_pruning` and `protocol`.
  - Keep the `cv` key for the splitter description.
  
  Verify: fast tracking tests log an info with and without ASHA fields and assert which params exist.
- [x] 1.3 In `src/hpo_template/search.py`, create `_BaseSearch` holding the session pipeline (design D1).
  - Add the hooks `_validate_protocol`, `_resolve_folds` and `_pruning`.
  - Call `_resolve_folds` before `cluster.connect`.
  - Resolve `PruningSettings` once in `fit`, then drive tuning, tracking, the refit, `_stepwise`, `_best_training_length` and the stored `self._pruning_settings` from it. Nothing reads `self.enable_pruning`/`self.max_iter` after resolution.
  - Define the shared defaults as module constants.
  
  Verify: covered by groups 2 and 3, since the base is not instantiable.
- [x] 1.4 Change `promotion._champion_training_length` to read the budget from `search._pruning_settings` instead of `search.max_iter`, and update the `promotion.py`/`tuning.py` docstrings that name `HPOSearchCV`. Verify: a fast test fits a holdout search, calls `set_params(max_iter=…)`, promotes, and the probe uses the fitted budget.

## 2. HoldoutSearch

- [x] 2.1 Add `HoldoutSearch(_BaseSearch)` with the full explicit signature: shared params plus `validation=0.2`, `enable_pruning=True`, `max_iter=1000`, `grace_period=10` and `reduction_factor=3`.
  - Its `_validate_protocol` validates the ASHA params whether or not pruning is enabled, and runs the step-wise check. The error names `enable_pruning=False` and `CVSearch`.
  
  Verify: fast construction, clone and `get_params` tests; the scenario "Invalid schedule with pruning disabled"; and the plain-pipeline scenario in the stepwise-training delta.
- [x] 2.2 Implement holdout `_resolve_folds` per design D3.
  - Reject `numbers.Integral`, `bool` and `None`.
  - Fraction split with `ceil(round(f*n, 9))`.
  - Reject a fraction combined with groups.
  - Other values go through `check_cv`.
  - For every form, require exactly one pair with both sides non-empty.
  - Record `holdout(fraction=<f>)` as the splitter description.
  
  Verify: fast tests (no Ray) for every scenario under "Holdout validation split" and "Holdout validation rejects anything but one split" in the search-estimator delta. That includes 0.25×400 giving 300/100, 0.07×400 giving 28, one index pair, `GroupShuffleSplit(n_splits=1)` with groups, `np.int64(5)`/`True`/`None`, an all-validation `PredefinedSplit` and a fraction with groups.
- [x] 2.3 Extend the `in_process_tuning` fixture in `tests/conftest.py` so that a pruning session's fake trial reports `steps`/`best_step`. Add a `make_holdout_search` helper. Verify: fast tests fit and promote a pruning `HoldoutSearch` through `fit_with_length`, with a champion config both tried and untried in the session (the probe path), and check the "Holdout results" scenarios (one split column, std 0).
- [x] 2.4 Port the slow pruning tests in `tests/test_search.py` and `tests/test_tracking.py` to `HoldoutSearch`: single split, pruning disabled, greedy never prunes, schedule minimum, best-step score/length. Delete the multi-fold-pruning test and replace it with the stepwise-training delta's 5-fold `validation` scenario. Leave `tests/test_tuning.py` as is. Verify: `uv run pytest -m slow -k "prun or holdout or stepwise"` passes.

## 3. CVSearch

- [x] 3.1 Add `CVSearch(_BaseSearch)` with the full explicit signature: shared params plus `cv=None`, and no pruning params. Its `_resolve_folds` uses `check_cv` with the classifier flag, and `_pruning()` returns `None`. Verify:
  - `CVSearch(..., enable_pruning=True)` raises `TypeError`.
  - New tests cover a `GroupKFold` with groups, the per-fold mean with `cv=5`, and a single `PredefinedSplit` without pruning.
  - With `refit=True` and `refit=False`, `fit` succeeds, `_stepwise` is `False` and `_best_training_length` is `None`.
  - A promote test refits with a plain `fit`.
- [x] 3.2 Add a signature-parity test.
  - The parameters shared by `HoldoutSearch` and `CVSearch` have identical names.
  - Their defaults are identical by identity (so `np.nan` compares correctly).
  - For both classes, constructing with a distinct sentinel per parameter gives `getattr(est, k) is sentinel`.
  
  Verify: the test passes, and it fails when one class's default constant is swapped for a literal of a different value.

## 4. Tracking across protocols

- [x] 4.1 Wire `protocol` and the ASHA fields from both classes into `ParentRunInfo`. Verify: fast tests assert each scenario under "Validation protocol recorded" in the experiment-tracking delta: holdout with pruning on, holdout with pruning off, and `CVSearch` with `cv=3`/`5`.
- [x] 4.2 Add cross-protocol seeding tests, slow where they need real trials. Verify each scenario under "Parents across protocols" in the experiment-tracking delta passes, asserting the selected configs and parent provenance:
  - warm `HoldoutSearch` ← `CVSearch` parent
  - warm `CVSearch` ← pruned `HoldoutSearch` parent
  - greedy `CVSearch` ← `HoldoutSearch` parent

## 5. Migrate callers, remove HPOSearchCV

- [x] 5.1 Migrate every remaining test constructor (`tests/test_search.py`, `test_tracking.py`, `test_promotion.py`, `test_readme.py`, any others) to the class matching its protocol. Keep `make_search`-style fixtures on `CVSearch`. In `tests/test_readme.py`, make `_configured_search` patch the `fit` of the class each README block constructs. Verify: `uv run pytest` passes.
- [x] 5.2 Update `demo/demo_config.py`.
  - Build a `HoldoutSearch` with `validation=data.validation`, dropping `enable_pruning=True`.
  - Rename `SessionData.cv` to `validation` and update `tests/test_demo.py:110,115,135,148`.
  - Update the module docstring.
  
  Verify: `uv run pytest tests/test_demo.py -m "not k8s"` passes, including the slow cases.
- [x] 5.3 Rewrite every README occurrence. Verify: `tests/test_readme.py` passes, and `grep -n HPOSearchCV README.md` shows only the migration note.
  - **Quickstart:** `HoldoutSearch` with the default `validation=0.2` and no hand-built `PredefinedSplit`.
  - **Run modes:** the `s1`/`s2`/`s3` examples.
  - **"Cross-validation and scoring":** becomes "Validation and scoring". It covers both classes and the trailing, unshuffled and unstratified fraction (Keras convention), and points to the alternatives:
    - `StratifiedShuffleSplit(n_splits=1)`
    - `GroupShuffleSplit(n_splits=1)` (a fraction with groups errors)
    - `PredefinedSplit` from `temporal_split` for time-bucketed data
  - **"StepwisePipeline and pruning":** on by default for `HoldoutSearch` and absent on `CVSearch`.
    - The step-wise error names both ways out.
    - `max_iter` is the search's step budget (rounds, passes or epochs, per the final estimator). It is not the estimator's own `model__max_iter` (LightGBM's round alias, scikit-learn's `SGD*`/`MLP*` iterations), which is honoured separately. Training ends at whichever comes first (design D2). The same note goes in the `HoldoutSearch` docstring.
    - `best_score_` under pruning is the best-step score and isn't comparable with CV scores.
  - **Classification:** the "stratified folds for integer `cv`" line now applies to `CVSearch`.
  - **Data provenance:** the splitter is recorded for both protocols.
  - **Promotion:** cross-protocol champion training length (design Risks).
  - **Tracking:** `protocol` and the conditional ASHA params.
  - **Shared storage and Concurrency examples:** these use non-step-wise estimators, so they use `CVSearch`.
  - **"Migrating…":** a three-line `HPOSearchCV` → `HoldoutSearch`/`CVSearch` mapping.
- [x] 5.4 Delete `HPOSearchCV`. Export `HoldoutSearch` and `CVSearch` from `src/hpo_template/__init__.py` (`__all__`), and update the `search.py` module docstring. Add a test that `from hpo_template import HPOSearchCV` raises `ImportError`. Verify: `grep -rn HPOSearchCV src demo tests README.md` matches only that test and the README migration note.

## 6. Integration

- [x] 6.1 Run the full suite except the kind environment (`uv run pytest -m "not k8s"`, which is what CI runs), and `uv run pytest -m k8s` only if kind is up. Run `openspec validate split-search-by-validation-protocol --strict`. Verify: all succeed.

## Workflow follow-up

- Archive the change once implementation and review are done; the archive syncs the four delta specs into `openspec/specs/`.
- Separate follow-up change: explicit validation data (`fit(X, y, X_val=, y_val=)`); see design Non-Goals.
