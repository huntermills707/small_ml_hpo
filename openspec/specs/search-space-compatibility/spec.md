# search-space-compatibility Specification

## Purpose

Decides whether configs from earlier sessions can be reused under the current search space, filtering out seeds that no longer fit and forcing a fresh start when the hyperparameters themselves have changed.

## Requirements

### Requirement: Search-space definition
The search space SHALL list each hyperparameter with a name, a type (float, log-scaled float, integer or categorical), bounds or a list of choices, and an optional declared default. A declared default outside its hyperparameter's bounds or choices SHALL be rejected when the configuration is loaded.

#### Scenario: Default outside its bounds
- **WHEN** a hyperparameter with bounds `[0.01, 0.3]` declares a default of `0.5`
- **THEN** configuration loading fails with an error naming the hyperparameter

### Requirement: Search-space fingerprint
Every session SHALL record a fingerprint of its search space, along with the full space definition. The fingerprint SHALL be the same for two definitions with identical names, types, bounds, choices and defaults, regardless of the order hyperparameters are listed in.

#### Scenario: Reordered definition
- **WHEN** two sessions use the same hyperparameters listed in a different order
- **THEN** both record the same fingerprint

#### Scenario: Changed bound
- **WHEN** one hyperparameter's upper bound changes between sessions
- **THEN** the two sessions record different fingerprints

### Requirement: Out-of-space seeds are dropped
When a parent session uses the same hyperparameter names as the current space, each candidate seed SHALL be checked against the current bounds and choices. A seed with any value outside them SHALL be dropped. Each drop SHALL be recorded along with the hyperparameter that caused it.

#### Scenario: Range narrowed
- **WHEN** `learning_rate` was searched in `[0.01, 0.3]` and is now searched in `[0.01, 0.1]`
- **THEN** candidates with `learning_rate = 0.2` are dropped, and those with `learning_rate = 0.05` are kept

#### Scenario: Range widened
- **WHEN** a hyperparameter's range was widened since the parent session
- **THEN** no candidate is dropped because of that hyperparameter

### Requirement: Removed hyperparameters force a fresh start
When the current space lacks a hyperparameter that a parent session's space contained, the session SHALL be forced to a fresh start. A hyperparameter whose type changed SHALL be treated as both removed and added.

#### Scenario: Hyperparameter removed
- **WHEN** a parent session searched `min_child_samples` and the current space does not include it
- **THEN** the session is forced to a fresh start and records the removed hyperparameter as the reason

#### Scenario: Type changed
- **WHEN** `num_leaves` was an integer hyperparameter and is now categorical
- **THEN** the session is forced to a fresh start and records the type change as the reason

### Requirement: Added hyperparameters follow a configurable policy
When the current space has a hyperparameter that a parent session's space lacked, the system SHALL apply the configured policy. Under `fresh`, the session SHALL be forced to a fresh start. Under `defaults`, if every added hyperparameter declares a default, each seed SHALL be given those defaults and the session SHALL continue. If any added hyperparameter lacks a default, the session SHALL be forced to a fresh start.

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
A forced fresh start SHALL run a warm session as `fresh`, as defined by the run-mode fallback, and SHALL make a greedy session fail. In both cases the reason SHALL be recorded.

#### Scenario: Forced fresh start in greedy mode
- **WHEN** a greedy session's parent session searched a hyperparameter that has since been removed
- **THEN** the session fails before any trial runs, with an error naming the removed hyperparameter
