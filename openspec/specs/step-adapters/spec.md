# step-adapters Specification

## Purpose

Defines the extension point through which any final estimator becomes able to train step by step and be pruned: the built-in library adapters, user-registered adapters, a minimal step protocol for bring-your-own estimators, and a conformance check that verifies any of them.

## Requirements

### Requirement: Step adapter selection order
Each final estimator SHALL be matched to exactly one step adapter, tried in this order:
1. user-registered adapters, the most recent registration first;
2. the step protocol implemented on the estimator;
3. the built-in LightGBM and XGBoost adapters;
4. the generic incremental-fitting fallback.

A final estimator matching none of them SHALL be reported as not step-wise.

#### Scenario: Registered adapter wins over a built-in one
- **WHEN** a user registers an adapter that matches XGBoost regressors and fits a holdout search with pruning on a stepwise pipeline ending in an XGBoost regressor
- **THEN** the session trains step by step through the user's adapter, not the built-in XGBoost adapter

#### Scenario: Protocol wins over incremental fitting
- **WHEN** a final estimator implements both the step protocol and `partial_fit`
- **THEN** step-wise training uses the step protocol

### Requirement: Registering a step adapter
The package SHALL let users register a step adapter for final estimators they cannot modify. A registered adapter SHALL take part in matching for every session started after its registration in that process and in its trials. The built-in adapters SHALL be provided through the same registration mechanism.

#### Scenario: Third-party estimator made step-wise
- **WHEN** a user registers an adapter for a third-party estimator class that has no incremental fitting, then fits a holdout search with pruning on a stepwise pipeline ending in that class
- **THEN** each trial reports a validation score per step defined by the adapter, and poor trials can be pruned

### Requirement: Step protocol
A final estimator SHALL be step-wise when it provides the protocol's step method. Each call SHALL train one more step on the given rows; the first call on an unfitted estimator SHALL start training from scratch. Step-wise training SHALL always start from an unfitted clone of the configured estimator and SHALL score the estimator itself after each step.

#### Scenario: One epoch per step
- **WHEN** a stepwise pipeline ends in a neural-net estimator whose step method trains one epoch, and it trains step by step for 5 steps
- **THEN** the estimator was trained for exactly 5 epochs and one validation score was reported after each epoch

### Requirement: Protocol declared training length
When a protocol estimator declares its own training length (for example, its maximum number of epochs), step-wise training SHALL treat that length as the estimator's own configured length, exactly as the number of estimators is treated for the boosting libraries.

#### Scenario: Declared length shorter than the budget
- **WHEN** a protocol estimator declares a length of 50 epochs and the search's step budget is 1000
- **THEN** each trial that is not pruned trains exactly 50 epochs and is recorded as completed

#### Scenario: No declared length
- **WHEN** a protocol estimator declares no length and the step budget is 200
- **THEN** each trial that is not pruned trains 200 steps

### Requirement: Protocol declared patience
When a protocol estimator declares a patience, step-wise training SHALL stop after that many consecutive steps without improving on the best validation score, measured with the session's scorer.

#### Scenario: Patience ends a trial early
- **WHEN** a protocol estimator declares a patience of 5 and its validation score last improved at step 12
- **THEN** step-wise training stops after step 17 and records step 12 as the best step

### Requirement: Protocol exact-length refit
Refitting a protocol estimator for a given training length SHALL call its step method exactly that many times on an unfitted clone of the configured estimator, without changing any of the estimator's parameters.

#### Scenario: Refit to the best step
- **WHEN** the best trial of a session with a protocol estimator had its best step at 23
- **THEN** the best estimator is refit with exactly 23 calls of its step method, and its parameters equal the best config

### Requirement: Incremental-fitting fallback
A final estimator matched by no other adapter but providing `partial_fit` SHALL train one step per `partial_fit` call over the training rows, on an unfitted clone, without patience and with no declared length, so that a trial that is not pruned runs exactly the step budget.

#### Scenario: Fallback runs the budget
- **WHEN** a stepwise pipeline ends in an incremental linear model and the step budget is 30
- **THEN** a trial that is not pruned makes exactly 30 `partial_fit` calls

### Requirement: Multi-epoch incremental fitting rejected
A skorch neural net that would reach the incremental-fitting fallback SHALL be reported as not step-wise. The error SHALL state that its incremental fitting trains several epochs per call and SHALL point to the skorch step-protocol recipe.

#### Scenario: Plain skorch net with pruning
- **WHEN** a holdout search with pruning enabled is fitted with a stepwise pipeline ending in an unmodified skorch net
- **THEN** fitting fails before anything is recorded, with an error naming the net, its multi-epoch incremental fitting and the skorch recipe

### Requirement: Adapter trial setup
A step adapter SHALL be able to prepare a trial's estimator before training, given the trial's reserved resources. That preparation SHALL apply only to the trial's own clone, inside the trial; it SHALL NOT change the recorded config, the best estimator's refit or promotion refits.

#### Scenario: Setup confined to the trial
- **WHEN** an adapter's trial setup sets a thread count on the trial's estimator
- **THEN** each trial trains with that thread count, while the recorded config and the best estimator's parameters do not contain it

### Requirement: Step conformance check
The package SHALL provide a public check that runs a step-wise estimator, or one with a registered adapter, on small data without the tuning engine. It SHALL check step numbering, patience, exact-length refit call counts and prediction equivalence, unchanged parameters and classifier step-wise predictions, failing with a message naming the violated property.

#### Scenario: Properties checked
- **WHEN** the check runs on an estimator
- **THEN** it verifies that steps are reported as 1, 2, 3 and so on, that patience stops training at the right step, that an exact-length refit performs the requested number of steps and equals training that many steps, that step-wise training leaves the estimator's parameters unchanged, and that a classifier's step-wise predictions follow its `classes_`

#### Scenario: Conforming estimator passes
- **WHEN** the check runs on a stepwise LightGBM pipeline
- **THEN** it passes

#### Scenario: Incorrect exact-length refit detected
- **WHEN** the check runs on a toy estimator whose predictions change at every step, using an adapter whose exact-length refit performs one more step than requested
- **THEN** it fails with a message stating that the exact-length refit does not equal training for the requested number of steps

### Requirement: Reference neural-net recipes
The project SHALL ship reference recipes that make a skorch net and a scikeras model satisfy the step protocol, with one epoch per step and the wrapper's own validation split and early stopping disabled while stepping. Both recipes SHALL pass the conformance check in continuous integration against the exact versions in the committed dependency lockfile.

#### Scenario: Recipe epoch equivalence
- **WHEN** either recipe trains for N protocol steps with a fixed seed
- **THEN** its result equals an ordinary fit of the corresponding library estimator configured for N epochs with the same seed

#### Scenario: Recipes verified
- **WHEN** continuous integration runs with the neural-net extras installed from the committed dependency lockfile
- **THEN** the skorch and scikeras recipes each pass the conformance check and their epoch-equivalence tests, and a holdout search with pruning runs a short session with each
