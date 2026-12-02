# Spec Delta

## MODIFIED Requirements

### Requirement: Within-run percentile score
Within each parent session, candidates SHALL be ranked by that session's recorded validation score in that session's recorded direction. Sessions recorded by the search estimator SHALL record the direction as greater-is-better; sessions recorded before it keep their recorded direction. Each candidate SHALL get a percentile score of `(count - rank + 1) / count`, where `count` is the number of candidates in that session and rank 1 is the best. Tied candidates SHALL share the better rank.

#### Scenario: Percentiles in one run
- **WHEN** a parent session has 4 candidates with distinct scores
- **THEN** their percentile scores, from best to worst, are 1.0, 0.75, 0.5 and 0.25

#### Scenario: Single candidate
- **WHEN** a parent session has exactly one candidate
- **THEN** that candidate's percentile score is 1.0

#### Scenario: Legacy parent with a minimized metric
- **WHEN** a parent session recorded before the search estimator minimized RMSE
- **THEN** its candidate with the lowest RMSE gets percentile score 1.0
