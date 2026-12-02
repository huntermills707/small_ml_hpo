# Spec Delta

## MODIFIED Requirements

### Requirement: Refit on the current snapshot
The system SHALL refit both the challenger's config and the current champion's config on the current snapshot's training and validation sets combined. For a step-wise model, each refit SHALL use a training length determined from the current snapshot's validation set; a single-fit model SHALL be refit by a single fit. Both refits SHALL use the same random seed.

#### Scenario: Champion refit on new data
- **WHEN** the champion was registered from a session on an earlier data version
- **THEN** its config is trained again on the current snapshot before any comparison, and its earlier model is not used for the comparison

#### Scenario: Single-fit model refit
- **WHEN** the model is a scikit-learn pipeline without step-wise training
- **THEN** the challenger and champion configs are each fitted once on the training and validation sets combined, with no training-length search

### Requirement: Champion config must be runnable
The champion's config SHALL be considered runnable only if the champion was trained with the current model identity and its hyperparameter names match the current search space, after any declared defaults are filled in under the `defaults` policy. Values outside the current bounds SHALL NOT make it unrunnable. If the champion's config is not runnable, the session SHALL fail with an error, unless the user explicitly allows promotion without a baseline.

#### Scenario: Champion uses a removed hyperparameter
- **WHEN** the champion's config contains a hyperparameter that the current space no longer has, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error naming the hyperparameter, and the registry is unchanged

#### Scenario: Promotion without a baseline allowed
- **WHEN** the champion's config is not runnable and the user has allowed promotion without a baseline
- **THEN** the challenger is refit, registered and marked champion, and the session records the decision "promoted without baseline"

#### Scenario: Champion value outside current bounds
- **WHEN** the champion's `learning_rate` lies outside the current, narrower range
- **THEN** the champion's config is still refit and compared

#### Scenario: Champion trained as a different model
- **WHEN** the champion version was trained as LightGBM, the session tunes a scikit-learn pipeline, and promotion without a baseline is not allowed
- **THEN** the session fails before any trial runs, with an error stating the model change, and the registry is unchanged
