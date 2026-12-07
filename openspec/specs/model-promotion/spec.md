# model-promotion Specification

## Purpose

Decides after each session whether the best new config replaces the current champion, by refitting both on the current snapshot and comparing them on test data that the search never saw.

## Requirements

### Requirement: Challenger selection
After a session's trials finish, the challenger SHALL be the completed trial with the best validation score under the session's scorer, refit as the search's best estimator. If no trial completed, `fit` SHALL fail, so no promotion can follow.

#### Scenario: Best trial becomes challenger
- **WHEN** a session completes 25 trials and prunes 15
- **THEN** the challenger is the config of the completed trial with the best validation score

#### Scenario: Nothing completed
- **WHEN** every trial in a session failed or was pruned
- **THEN** `fit` fails with an error, and the registry is unchanged

### Requirement: Refit on the current snapshot
The system SHALL refit both configs on all data passed to `fit`, which the fitted search retains for this purpose; `promote` SHALL NOT take the training data again. Step-wise sessions SHALL use the trial's best step, or a fresh step-wise run on the session's validation split for a config not tried there. Other sessions SHALL use one fit. Both refits SHALL use the session's common refit seed.

#### Scenario: Champion refit on new data
- **WHEN** the champion was registered from a session on an earlier data version
- **THEN** its config is trained again on the data passed to this session's `fit` before any comparison, and its earlier model is not used for the comparison

#### Scenario: Promotion without passing training data again
- **WHEN** a search is fitted on a training set and `promote` is later called with only the test set
- **THEN** both configs are refit on the training set passed to `fit`

### Requirement: Comparison on held-out test data
The system SHALL score both refit models on the test data passed to `promote`, using the session's scorer. The challenger SHALL be promoted only if its score exceeds the champion's by more than a configurable margin, in scorer units. Otherwise the champion's config SHALL be retained.

#### Scenario: Challenger wins
- **WHEN** the scorer is negated RMSE, the margin is 0.5, the refit champion scores -42.0 and the refit challenger scores -41.0
- **THEN** the challenger is promoted

#### Scenario: Win within the margin
- **WHEN** the scorer is negated RMSE, the margin is 0.5, the refit champion scores -42.0 and the refit challenger scores -41.8
- **THEN** the champion's config is retained

### Requirement: A new champion version every session
Whichever config wins, each promotion SHALL register its refit model as a new version in the model registry and mark that version as the champion. A retained champion SHALL therefore still gain a new version trained on the current snapshot.

#### Scenario: Champion retained
- **WHEN** the champion's config wins the comparison
- **THEN** a new registry version holding the champion's config refit on the current snapshot becomes the champion, and the previous version keeps its history

### Requirement: First promotion
When the registry has no champion, the challenger SHALL be refit and registered as the champion without a comparison. The session SHALL record this as a first promotion.

#### Scenario: First session
- **WHEN** the first fresh session of a new project completes
- **THEN** its challenger is refit, registered and marked champion, and the session records the decision "first promotion"

### Requirement: Champion config must be runnable
Champion configs SHALL pass mode-specific runnability. Fresh/warm require the searched names to match the current space after `defaults` fills declared defaults; out-of-bounds values remain runnable. Entries that only carry the session's common refit seed (deep `random_state` parameters) SHALL NOT count as removed hyperparameters; the full resolved config, seed included, is validated against the estimator. Greedy applies the complete config verbatim through `set_params`, without current-space checks. An unrunnable champion SHALL fail the session unless promotion without a baseline is allowed.

#### Scenario: Champion uses a removed hyperparameter
- **WHEN** a fresh or warm session's champion config contains a hyperparameter that the current space no longer has, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error naming the hyperparameter, and the registry is unchanged

#### Scenario: Greedy champion uses a hyperparameter removed from the space
- **WHEN** a greedy session's champion config contains a hyperparameter removed from the current space, and the current estimator still accepts that parameter
- **THEN** the champion config is refit verbatim and compared normally

#### Scenario: Promotion without a baseline allowed
- **WHEN** the champion's config is not runnable and the user has allowed promotion without a baseline
- **THEN** the challenger is refit, registered and marked champion, and the session records the decision "promoted without baseline"

#### Scenario: Champion value outside current bounds
- **WHEN** the champion's `learning_rate` lies outside the current, narrower range
- **THEN** the champion's config is still refit and compared

### Requirement: Runnability checked before tuning
When the search names a registered model, the system SHALL check whether the champion's config is runnable before any trial runs, and SHALL check again when `promote` is called.

#### Scenario: Forced fresh start with an unrunnable champion
- **WHEN** a warm session is forced to a fresh start because a hyperparameter the champion used was removed, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error naming the hyperparameter, and no trials are recorded

### Requirement: Champion version carries its full config
Every registered version SHALL store the complete resolved config used to train it, the estimator identity, the scorer, the data version it was trained on, the test data version it was compared on, the session that produced it, both test scores from its comparison, and the champion version it was compared against (none for a first promotion or a promotion without baseline).

#### Scenario: Reading the champion's config
- **WHEN** a later session needs the current champion's config
- **THEN** the config is read in full from the champion version's own record, without consulting any trial

#### Scenario: Auditing the champion history
- **WHEN** versions 1, 2 and 3 were each promoted in turn by three sessions
- **THEN** version 1 records no baseline, version 2 records version 1 as its baseline, and version 3 records version 2

### Requirement: Common refit seed
Each fit SHALL derive or generate one recorded integer refit seed. After resolving each best-estimator or promotion config, the system SHALL apply that seed to every corresponding deep `random_state` parameter. Registered versions SHALL store the actual resolved config including this seed.

#### Scenario: Unseeded estimators receive one common refit seed
- **WHEN** the estimator's `random_state` is `None` and a search is fitted and promoted
- **THEN** the search generates one integer refit seed, records it, and applies it to both the champion and challenger refits

#### Scenario: Searched random states are aligned for promotion
- **WHEN** champion and challenger configs contain different searched `random_state` values
- **THEN** promotion replaces both with the session's common refit seed and registers the winner's actual seeded config

### Requirement: Champion trained with a different estimator is not runnable
A champion trained with an estimator identity (the pipeline's step names and each estimator type's module and qualified name) different from the current search's SHALL be treated as not runnable, with the same outcome as other unrunnable champions: the session fails unless promotion without a baseline is allowed.

#### Scenario: Champion trained with a different estimator
- **WHEN** the champion was trained with a pipeline ending in LightGBM, the current search tunes a pipeline ending in a random forest, and promotion without a baseline is not allowed
- **THEN** fitting fails before any trial runs, with an error stating the estimator change, and the registry is unchanged

#### Scenario: Same class name from a different module
- **WHEN** the champion's final step was scikit-learn's random forest and the current search's final step is a user class with the same name in another module
- **THEN** the identities differ and the champion is not runnable

### Requirement: Promotion is an explicit step after fit
Promotion SHALL run only when `promote(X_test, y_test)` is called on a search that was fitted with refit enabled and that names a registered model. `fit` alone SHALL NOT change the registry. Each fitted session SHALL be promoted at most once; a second call SHALL fail without changing the registry.

#### Scenario: Fit without promote
- **WHEN** a search naming a registered model is fitted and `promote` is never called
- **THEN** the registry is unchanged

#### Scenario: No registered model named
- **WHEN** `promote` is called on a search that names no registered model
- **THEN** it fails with an error stating that a model name is required, and the registry is unchanged

#### Scenario: Second promotion of one session
- **WHEN** `promote` is called twice on the same fitted search
- **THEN** the second call fails with an error, and the registry keeps the first call's result

### Requirement: Promotions sharing a local lock directory are serialized
Promotions of the same registered model under the same tracking URI, started by processes that share one local temporary directory (in practice, the same machine or container), SHALL run one at a time: each SHALL read the champion, compare, register and update the champion only after any earlier one has finished.

#### Scenario: Two processes sharing a temp directory
- **WHEN** two processes sharing one temporary directory promote fitted sessions naming the same registered model at the same time
- **THEN** one promotion finishes before the other reads the champion, and the second compares against the champion the first one set

### Requirement: Serialization between independent drivers is the scheduler's responsibility
The system SHALL NOT coordinate promotions started by processes that do not share a local temporary directory. Running at most one promotion of a registered model at a time across such drivers SHALL be the responsibility of whatever schedules the sessions, and the documentation SHALL say so and show example scheduler settings.

#### Scenario: Promotions from two independent drivers
- **WHEN** two sessions in drivers that share no temporary directory promote the same registered model at overlapping times
- **THEN** the system provides no mutual exclusion between them, and the outcome follows the concurrent-champion-change requirement

### Requirement: Concurrent champion change detected
After its comparison and before recording its decision on the parent run or marking a new version as champion, promotion SHALL read the champion again. If it differs from the champion the comparison used (including a champion appearing where there was none), promotion SHALL leave the champion unchanged, record no decision, record the conflict on the parent run and fail with an error naming the registered model and advising serializing promotions per model.

#### Scenario: Champion replaced during promotion
- **WHEN** a session reads champion version 3, and another session marks version 4 as champion before this session records its decision
- **THEN** this promotion fails with the concurrent-promotion error, version 4 stays champion, the parent run records the conflict and no promotion decision

#### Scenario: First promotion raced
- **WHEN** a session finds no champion, and another session registers a champion before this session records its decision
- **THEN** this promotion fails with the concurrent-promotion error, and the other session's version stays champion

#### Scenario: Champion registered by another tool
- **WHEN** the champion alias is moved during a promotion to a version that carries none of this system's records
- **THEN** this promotion fails with the concurrent-promotion error, not with an error about the foreign version's missing records

#### Scenario: No concurrent change
- **WHEN** no other session changes the champion during a promotion
- **THEN** promotion completes as before, with no conflict recorded

### Requirement: Version registered before a conflict is marked
A version registered by a promotion that then failed with a concurrent-champion conflict SHALL remain in the registry, SHALL NOT be champion, and SHALL be marked as not promoted because of the conflict, replacing any decision recorded on it, so it is distinguishable from champion history.

#### Scenario: Inspecting the registry after a conflict
- **WHEN** a promotion fails with the concurrent-promotion error after registering version 5
- **THEN** version 5 exists without the champion alias, its recorded decision states it was not promoted because of a concurrent promotion, and it carries no "challenger promoted" or "champion retained" decision

### Requirement: A conflicted session is not promoted again
A fitted session whose promotion failed with a concurrent-champion conflict SHALL NOT be promotable again: a later `promote` call on it SHALL fail without moving the champion or registering a version, with an error stating that the session lost a concurrent promotion and must be re-fitted. A copy of the session taken before the conflict SHALL be rejected the same way, from the conflict status recorded on its registered version.

#### Scenario: Promote after a conflict
- **WHEN** `promote` is called again on a fitted search whose previous promotion failed with the concurrent-promotion error
- **THEN** the call fails with an error saying to re-fit the search, and the registry is unchanged

#### Scenario: Conflict marking interrupted by a failure
- **WHEN** the write marking the version as conflicted fails, and `promote` is called again
- **THEN** the call completes the conflict marking on the version and the run, the champion is unchanged, and the call fails with an error saying to re-fit the search

#### Scenario: Restored copy of a conflicted session
- **WHEN** `promote` is called on a copy of the session taken before the conflict, such as a restored pickle
- **THEN** the call fails the same way, from the conflict status recorded on its registered version, and the registry is unchanged

### Requirement: A promotion that already moved the champion is not repeated
If an earlier `promote` call moved the champion to the session's version and then failed, a later `promote` call SHALL fail without changing that version's recorded metadata.

#### Scenario: Promote after the champion already moved
- **WHEN** an earlier `promote` call moved the champion to this session's version and then failed, and `promote` is called again
- **THEN** the call fails and that version's recorded metadata is unchanged
