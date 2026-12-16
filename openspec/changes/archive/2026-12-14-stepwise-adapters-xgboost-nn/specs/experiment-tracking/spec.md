# Spec Delta

## ADDED Requirements

### Requirement: Step adapter recorded
Every parent run of a session that trains step by step SHALL record the name of the step adapter matched to its final estimator. Sessions that do not train step by step SHALL record no step adapter.

#### Scenario: XGBoost session
- **WHEN** a holdout search with pruning enabled completes with a stepwise pipeline ending in an XGBoost regressor
- **THEN** its parent run records the built-in XGBoost step adapter

#### Scenario: Session without step-wise training
- **WHEN** a cross-validation search completes
- **THEN** its parent run records no step adapter
