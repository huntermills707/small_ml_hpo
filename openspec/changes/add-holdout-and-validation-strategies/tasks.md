# Tasks

## 1. Strategy types and configuration

- [ ] 1.1 Add `TemporalHoldout`, `GroupHoldout`, `CustomHoldout` (with `fraction`, `as_feature`) to `data.py` and `TemporalWindow`, `Split` (single-split object or mask function; groups, as_feature) and `CrossValidation` (CV object; groups, as_feature) to a new `validation.py`, plus bare-object shorthand resolution by `get_n_splits`, each with a `describe()` → JSON-able dict (kind + `__qualname__` + `get_params()`, or the function name); verify with unit tests of `describe()` output, the shorthand (1 → Split, 5 → CrossValidation), and fraction range validation
- [ ] 1.2 Extend `UserConfig.from_module`: optional `holdout`/`validation`, optional `time_col`, legacy `SplitConfig` mapping, an error when both `split` and new fields are set, and an error when a `holdout` has no `validation`; verify with `tests/test_config.py` cases for each
- [ ] 1.3 Add `--holdout-values` (GroupHoldout only; error otherwise) and `--holdout-fraction` to the CLI, with values cast to the column's dtype after loading (a failed cast names the value); verify with `tests/test_cli.py` cases including an integer `site` column given `--holdout-values 17` and an uncastable value

## 2. Data preparation and versioning

- [ ] 2.1 Add golden tests pinning today's data versions with `SplitConfig(1, 1)` before touching `data.py`: a contiguous frame, and a frame with a missing period before the test window; verify they pass on the current code
- [ ] 2.2 Implement holdout masks (temporal, group with missing-value check, custom with shape/dtype checks) and deterministic partial sub-selection by row hash; verify with tests that the same rows are chosen across shuffled loader order and that the error texts name the missing value or mismatch
- [ ] 2.3 Build the pool in canonical order and the folds (one fold for TemporalWindow anchored at the temporal holdout cut, else at the pool's latest time; one fold for `Split` from its object or mask function; the CV object's folds for CrossValidation; groups passed when set), checking for empty sides, object errors, wrong mask shapes, and fold counts that don't match the wrapper (the error suggests the other wrapper); also test that with a temporal holdout plus a fraction, the unreserved recent rows land in validation, not training; verify with tests for GroupShuffleSplit as a `Split`, GroupKFold keeping groups together, TimeSeriesSplit chronological order, a 5-split object wrapped in `Split` being rejected, and too-few-groups failing before any trial
- [ ] 2.4 Extend `PreparedData` (`pool`, `folds`, descriptions, `excluded_cols`, `train`/`val` properties for single-fold) and `features` exclusion; verify that existing `tests/test_data.py` passes and a new test shows `site` excluded unless `as_feature=True`
- [ ] 2.5 Implement versioning: the legacy path when the config is the legacy mapping, otherwise v2 (header + test + pool + folds); verify the golden test still passes, and add tests that the group set, fraction and splitter params each change the version

## 3. Trials under cross-validation

- [ ] 3.1 Add the fold driver to `run_trial` when `len(folds) > 1`: lockstep `fit_steps(early_stopping=False)` across folds with per-step mean reports, early stopping on the mean using the adapter's `early_stopping_rounds`, the best mean step, and the same `SystemExit` handling as the single-fold loop; for single-fit models, one `fit` per fold and one mean report; verify with tuning tests (3-fold KFold) that a LightGBM trial records one fold-mean metric per step and its final metric equals the best mean, and that a pipeline trial reports once with the mean of 3 fold scores
- [ ] 3.2 Verify ASHA prunes a step-wise model (the trial is recorded as pruned, not failed) and greedy never prunes under CV, with a session test on the tiny frame (fresh with pruning, greedy all completed)

## 4. Promotion

- [ ] 4.1 Make promotion refit through the adapter on `data.pool`, and make the training-length fallback use the same strategy as the trials (single-fold step loop, or the fold driver's best mean step; none for single-fit models); verify with promotion tests for single-fold (unchanged lengths), 3-fold LightGBM (the length equals the best mean step), a 3-fold pipeline (single refit), and that partially held-out rows never enter the refit

## 5. Recording and docs

- [ ] 5.1 Log the `holdout`, `holdout_test_rows`, `validation` and `n_folds` params on the parent run and mark excluded columns in the feature schema tag; verify with a tracking test reading them back for a GroupHoldout + GroupKFold session
- [ ] 5.2 Document the strategies in `user_config.py` (commented examples) and add a README "Holdout and validation" section (new-site example, partial reservation, `Split` vs `CrossValidation` and the bare-object shorthand, GroupKFold, the CV cost note, and a recommendation to fix `random_state` on shuffling splitters); verify the README example config loads via `load_user_config` in a test
- [ ] 5.3 Run `uv run pytest -q` and the demo; verify both pass and the demo's data versions are unchanged
