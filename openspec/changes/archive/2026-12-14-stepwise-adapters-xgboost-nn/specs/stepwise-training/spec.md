# Spec Delta

## MODIFIED Requirements

### Requirement: Supported step-wise final estimators
Step-wise training SHALL support every final estimator matched by a step adapter (see step-adapters), one step being:
- a boosting round for LightGBM's and XGBoost's scikit-learn estimators;
- one call of the step method for step-protocol estimators;
- what the adapter defines for user-registered adapters;
- one pass over the training rows for other estimators with `partial_fit`.

Any other final estimator SHALL be reported as not step-wise.

#### Scenario: LightGBM rounds
- **WHEN** a stepwise pipeline ending in a LightGBM regressor with 300 estimators trains step by step under a step budget of 100
- **THEN** it reports one validation score per boosting round, up to 100

#### Scenario: XGBoost rounds
- **WHEN** a stepwise pipeline ending in an XGBoost regressor with 300 estimators trains step by step under a step budget of 100
- **THEN** it reports one validation score per boosting round, up to 100

#### Scenario: Incremental estimator
- **WHEN** a stepwise pipeline ends in an estimator with incremental fitting
- **THEN** each step is one incremental pass over the training rows, followed by a validation score

#### Scenario: Calibrated classifier is not step-wise
- **WHEN** a stepwise pipeline ends in a calibration meta-estimator
- **THEN** the pipeline reports that it cannot train step by step

### Requirement: Step limit and early stopping
The search's maximum number of steps SHALL be the pruning scheduler's budget, not an estimator setting: the search SHALL NOT change the final estimator's parameters to impose it. Step-wise training SHALL end at whichever comes first: the final estimator's own length (the boosting libraries' number of estimators, fixed or searched, or a protocol estimator's declared length), its own patience measured with the session's scorer on the validation rows, or the step budget.

#### Scenario: Searched number of estimators honored
- **WHEN** a trial's config sets LightGBM's number of estimators to 50 and the step budget is 100
- **THEN** the trial trains 50 rounds and is recorded as completed

#### Scenario: Step budget reached
- **WHEN** a LightGBM final with 300 estimators trains under a step budget of 100
- **THEN** training stops after round 100, the estimator's parameters are unchanged, and the trial is recorded as completed

#### Scenario: LightGBM early stopping
- **WHEN** a LightGBM final step sets 20 early-stopping rounds and the validation score stops improving after round 35
- **THEN** step-wise training stops at round 55 and records round 35 as the best step

#### Scenario: XGBoost early stopping
- **WHEN** an XGBoost final step sets 10 early-stopping rounds, no XGBoost `eval_set` is supplied, and the session scorer's validation score stops improving after round 40
- **THEN** step-wise training stops at round 50, records round 40 as the best step, and the estimator's parameters are unchanged

#### Scenario: Declared epoch length honored
- **WHEN** a protocol estimator declares 50 epochs and the step budget is 1000
- **THEN** a trial that is not pruned trains 50 epochs and is recorded as completed

## ADDED Requirements

### Requirement: XGBoost classifier step semantics
The step-wise view of an XGBoost classifier SHALL give the same `predict` and `predict_proba` results, in the same `classes_` order, as a fully fitted XGBoost scikit-learn classifier truncated to that boosting round. Labels SHALL be handled exactly as that classifier handles them; the system SHALL NOT encode labels on its behalf.

#### Scenario: Binary probabilities at a boosting round
- **WHEN** a stepwise XGBoost classifier trained on labels 0 and 1 is scored at round 10
- **THEN** its step view returns two probability columns in `classes_` order and predictions equal to those of the fully fitted classifier predicting with its first 10 rounds

#### Scenario: Labels XGBoost rejects
- **WHEN** a stepwise XGBoost classifier is trained step by step on string labels `"no"` and `"yes"`
- **THEN** training fails with XGBoost's own label error, exactly as a plain fit of that classifier would

### Requirement: Declared length above the step budget warned
When the final estimator's fixed configured length (not searched) is greater than the step budget and pruning is enabled, `fit` SHALL emit a warning naming both values and stating that training stops at the step budget. The warning SHALL be recorded on the parent run, and the session SHALL continue.

#### Scenario: Fixed epochs above the budget
- **WHEN** a holdout search with pruning enabled and `max_iter=30` is fitted with a protocol estimator declaring 50 epochs
- **THEN** `fit` warns that training stops at 30 of the 50 epochs, the warning is recorded on the parent run, and the session runs

#### Scenario: Searched nested estimator length is not fixed
- **WHEN** a holdout search uses a final pipeline step named `model` and its search space contains `model__n_estimators`
- **THEN** the configured estimator length is treated as searched, and `fit` does not emit the fixed-length-above-the-budget warning
