# Spec Delta

## MODIFIED Requirements

### Requirement: Champion version carries its full config
Every registered version SHALL store the complete resolved config used to train it, the estimator identity, the scorer, the data version it was trained on, the test data version it was compared on, the session that produced it, both test scores from its comparison, and the champion version it was compared against (none for a first promotion or a promotion without baseline).

#### Scenario: Reading the champion's config
- **WHEN** a later session needs the current champion's config
- **THEN** the config is read in full from the champion version's own record, without consulting any trial

#### Scenario: Auditing the champion history
- **WHEN** versions 1, 2 and 3 were each promoted in turn by three sessions
- **THEN** version 1 records no baseline, version 2 records version 1 as its baseline, and version 3 records version 2

## ADDED Requirements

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
