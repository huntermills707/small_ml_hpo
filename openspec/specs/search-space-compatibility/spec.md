# search-space-compatibility Specification

## Purpose

Decides whether configs from earlier sessions can be reused under the current search space, filtering out seeds that no longer fit and forcing a fresh start when the hyperparameters themselves have changed.

## Requirements

### Requirement: Search-space definition
The search space SHALL map estimator nested parameter names to Optuna distributions (float, log-scaled float, integer or categorical), with optional defaults declared separately. Fresh and warm sessions SHALL reject unknown names and defaults outside their distributions during `fit`, before recording. Greedy sessions SHALL record definitions for provenance but ignore their names, defaults, bounds and choices.

#### Scenario: Default outside its bounds
- **WHEN** a fresh or warm search has a hyperparameter with a float distribution `[0.01, 0.3]` and declares a default of `0.5`
- **THEN** fitting fails with an error naming the hyperparameter, and nothing is recorded

#### Scenario: Unknown parameter name
- **WHEN** a fresh or warm search space contains `model__no_such_param`
- **THEN** fitting fails with an error naming the parameter, and nothing is recorded

#### Scenario: Greedy ignores irrelevant space definitions
- **WHEN** a greedy search space contains an unknown parameter name or an out-of-distribution default, but the selected parent configs are accepted by the current estimator
- **THEN** fitting runs the selected configs without rejecting the search-space definitions

### Requirement: Search-space fingerprint
Every session SHALL record a fingerprint of its search space, along with the full space definition. The fingerprint SHALL be the same for two definitions with identical names, types, bounds, choices and defaults, regardless of the order hyperparameters are listed in.

#### Scenario: Reordered definition
- **WHEN** two sessions use the same hyperparameters listed in a different order
- **THEN** both record the same fingerprint

#### Scenario: Changed bound
- **WHEN** one hyperparameter's upper bound changes between sessions
- **THEN** the two sessions record different fingerprints

### Requirement: Out-of-space seeds are dropped
In a warm session, when a parent session uses the same hyperparameter names as the current space, each candidate seed SHALL be checked against the current distributions. A seed with any value outside them SHALL be dropped. Each drop SHALL be recorded along with the hyperparameter that caused it, and SHALL be reported to the user as a warning.

#### Scenario: Range narrowed
- **WHEN** `learning_rate` was searched in `[0.01, 0.3]` and is now searched in `[0.01, 0.1]`
- **THEN** candidates with `learning_rate = 0.2` are dropped with a warning naming `learning_rate`, and those with `learning_rate = 0.05` are kept

#### Scenario: Range widened
- **WHEN** a hyperparameter's range was widened since the parent session
- **THEN** no candidate is dropped because of that hyperparameter

### Requirement: Removed hyperparameters force a fresh start
In a warm session, when the current space lacks a hyperparameter that a parent session's space contained, the session SHALL be forced to a fresh start. A hyperparameter whose type changed SHALL be treated as both removed and added.

#### Scenario: Hyperparameter removed
- **WHEN** a warm session's parent session searched `model__min_child_samples` and the current space does not include it
- **THEN** the session is forced to a fresh start and records the removed hyperparameter as the reason

#### Scenario: Type changed
- **WHEN** `model__num_leaves` was an integer hyperparameter and is now categorical
- **THEN** the session is forced to a fresh start and records the type change as the reason

### Requirement: Added hyperparameters follow a configurable policy
In a warm session, when the current space has a hyperparameter that a parent session's space lacked, the system SHALL apply the configured policy. Under `fresh`, the session SHALL be forced to a fresh start. Under `defaults`, if every added hyperparameter declares a default, each seed SHALL be given those defaults and the session SHALL continue. If any added hyperparameter lacks a default, the session SHALL be forced to a fresh start.

#### Scenario: Defaults policy with defaults declared
- **WHEN** the policy is `defaults` and the added hyperparameter `bagging_fraction` declares a default of `1.0`
- **THEN** every seed from that parent session gets `bagging_fraction = 1.0`, and the session continues in its requested mode

#### Scenario: Defaults policy with a default missing
- **WHEN** the policy is `defaults` and an added hyperparameter declares no default
- **THEN** the session is forced to a fresh start and records which hyperparameter lacked a default

#### Scenario: Fresh policy
- **WHEN** the policy is `fresh` and the current space adds any hyperparameter
- **THEN** the session is forced to a fresh start

### Requirement: Checks apply to every parent session
The compatibility check SHALL be applied separately to each named parent session's space. If any one of them forces a fresh start, the whole session SHALL be forced to a fresh start.

#### Scenario: One incompatible parent among several
- **WHEN** a warm session names two parent sessions and only the older one used a hyperparameter that has since been removed
- **THEN** the whole session is forced to a fresh start and records which parent session caused it

### Requirement: Outcome of a forced fresh start
A forced fresh start SHALL run a warm session as `fresh`, as defined by the run-mode fallback, and SHALL record the reason.

#### Scenario: Forced fresh start in warm mode
- **WHEN** a warm session's parent session searched a hyperparameter that has since been removed
- **THEN** the session runs as fresh and records the removed hyperparameter as the fallback reason

#### Scenario: Forced fresh start in greedy mode
- **WHEN** a greedy session's parent session searched a hyperparameter that has since been removed from the current space
- **THEN** no fresh start is forced: the greedy session retrains the parent's configs as recorded, failing only if the estimator rejects a parameter name

### Requirement: Greedy sessions ignore the search space
A greedy session SHALL retrain the selected parent configs exactly as recorded, without checking them against the current search space and without filling defaults. The supplied search-space definitions SHALL be recorded for provenance but SHALL NOT constrain selected configs or champion refits. A greedy session SHALL fail before any trial runs if the estimator rejects a parameter name in a selected config or required champion config, naming the parameter.

#### Scenario: Greedy after the space changed
- **WHEN** a greedy session's parent searched `model__learning_rate` in `[0.01, 0.3]`, and the current space narrows it to `[0.01, 0.1]` and removes `model__reg_alpha`
- **THEN** the parent's best configs are retrained exactly as recorded, including their `learning_rate` and `reg_alpha` values

#### Scenario: Greedy with a parameter the estimator lacks
- **WHEN** a greedy session's selected config sets `model__reg_alpha` and the current estimator has no such parameter
- **THEN** the session fails before any trial runs, with an error naming `model__reg_alpha`

### Requirement: Estimator change forces a fresh start
In a warm session, when a named parent session tuned an estimator whose identity (the pipeline's step names and each estimator type's module and qualified name) differs from the current estimator's, the session SHALL be forced to a fresh start, recording the estimator change as the reason.

#### Scenario: Switch from LightGBM to a random forest
- **WHEN** a warm session tuning a pipeline ending in a random forest names a parent session whose pipeline ended in LightGBM
- **THEN** the session runs as fresh and records an estimator change as the fallback reason
