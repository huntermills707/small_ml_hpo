# Spec Delta

## ADDED Requirements

### Requirement: Concurrent sessions share a new experiment
When sessions in different processes start at the same time with the same experiment name and the experiment does not exist yet, each SHALL use the one experiment that ends up created, and none SHALL fail because another created it first. The existing artifact-location check SHALL then apply to that experiment.

#### Scenario: Two first sessions at once
- **WHEN** two sessions with the same new experiment name and no artifact location are fitted at the same time from two processes
- **THEN** both sessions record their parent runs in the same single experiment, and neither fails on the experiment's creation

#### Scenario: Racing creation with a different artifact location
- **WHEN** another process creates the experiment with artifact location `/a` while a session with artifact location `/b` is starting on the same new experiment name
- **THEN** the session fails with the existing error naming both locations, and no parent run is created
