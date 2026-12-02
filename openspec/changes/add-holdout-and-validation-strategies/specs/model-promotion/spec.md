# Spec Delta

## MODIFIED Requirements

### Requirement: Refit on the current snapshot
The system SHALL refit both the challenger's and the champion's config on all of the current snapshot's non-test rows. A step-wise model's refits SHALL use a training length from the current snapshot under the configured validation strategy (the best step, or the best fold-mean step under cross-validation). A single-fit model SHALL be refit by a single fit. Both refits SHALL use the same random seed.

#### Scenario: Champion refit on new data
- **WHEN** the champion was registered from a session on an earlier data version
- **THEN** its config is trained again on the current snapshot before any comparison, and its earlier model is not used for the comparison

#### Scenario: Refit under cross-validation
- **WHEN** a session tuning a step-wise model uses 5-fold cross-validation and the champion's config has no completed trial in this session
- **THEN** the champion's training length is the best fold-mean step of a 5-fold run on the current non-test rows, and the refit is trained on all non-test rows for that many steps

#### Scenario: Single-fit model refit
- **WHEN** the model is a scikit-learn pipeline without step-wise training
- **THEN** the challenger and champion configs are each fitted once on all non-test rows, with no training-length search

#### Scenario: Partially held-out new rows used in refit
- **WHEN** the holdout reserves half of a new site's rows for testing
- **THEN** the other half of that site's rows are part of both refits' training data, and none of the reserved half is
