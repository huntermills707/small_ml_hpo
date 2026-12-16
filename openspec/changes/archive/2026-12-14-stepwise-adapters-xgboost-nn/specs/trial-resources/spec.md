# Spec Delta

## MODIFIED Requirements

### Requirement: Unset all-cores thread settings resolved per trial
An estimator whose unset thread setting resolves to using every core SHALL have that unset setting resolved to the trial's CPU count on the trial's internal clone only. This SHALL cover LightGBM's `n_jobs=None` (which LightGBM itself turns into an explicit all-cores `num_threads`) and XGBoost's `n_jobs=None`, and any other setting a step adapter's trial setup resolves. Explicit settings, the recorded config and the driver refits SHALL be unaffected.

#### Scenario: Unset LightGBM thread count follows the reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2}` and a LightGBM estimator whose `n_jobs` is left unset is fitted
- **THEN** every trial's LightGBM fit trains with 2 threads, while the best estimator's refit on the driver and the registered config keep `n_jobs` unset

#### Scenario: Unset XGBoost thread count follows the reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2}` and an XGBoost estimator whose `n_jobs` is left unset is fitted
- **THEN** every trial's XGBoost fit trains with 2 threads, while the best estimator's refit on the driver and the registered config keep `n_jobs` unset

## ADDED Requirements

### Requirement: Trial thread environment
Each trial process SHALL set the standard native thread-count environment variables (OpenMP, MKL and OpenBLAS) to the trial's CPU count before the trial's estimator is loaded, so that libraries that read them at import size their thread pools to the reservation.

#### Scenario: Torch sized by the environment
- **WHEN** a search with `resources_per_trial={"cpu": 2}` runs trials whose estimator uses torch and sets no thread count
- **THEN** every trial's torch intra-op thread pool has at most 2 threads

### Requirement: Effective trial threads recorded
Each child run SHALL record the effective thread count of every library in the trial that exposes one. When any recorded count exceeds the trial's CPU count, the child run SHALL record a warning naming the library, its thread count and the reservation, and the trial SHALL continue.

#### Scenario: Thread count above the reservation
- **WHEN** a trial reserving 2 CPUs trains an estimator that sets torch to 8 threads
- **THEN** its child run records torch's effective thread count of 8 and a warning naming torch, 8 threads and the 2-CPU reservation

#### Scenario: Thread count within the reservation
- **WHEN** a trial reserving 2 CPUs trains with torch at 2 threads
- **THEN** its child run records the thread count and no thread warning

#### Scenario: Pruned trial retains its thread count
- **WHEN** a step-wise trial has reported at least one training step and is then pruned
- **THEN** its child run records the effective thread counts from its last landed step report, including any over-reservation warning, without requiring a post-pruning report
