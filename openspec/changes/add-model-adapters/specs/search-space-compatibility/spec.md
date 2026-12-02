# Spec Delta

## ADDED Requirements

### Requirement: A model change forces a fresh start
When a named parent session tuned a model whose identity differs from the current model's identity, the session SHALL be forced to a fresh start, recording the model change as the reason. Parent sessions recorded before models were pluggable SHALL be treated as having tuned LightGBM.

#### Scenario: Switch from LightGBM to a pipeline
- **WHEN** a warm session tuning a scikit-learn pipeline names a parent session that tuned LightGBM
- **THEN** the session runs as fresh and records a model change as the fallback reason

#### Scenario: Greedy across a model change
- **WHEN** a greedy session names a parent session that tuned a different model
- **THEN** the session fails before any trial runs, with an error stating the model change
