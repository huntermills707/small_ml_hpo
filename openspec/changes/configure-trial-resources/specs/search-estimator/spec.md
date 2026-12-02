## REMOVED Requirements

### Requirement: Trial concurrency and resources
**Reason**: Moved to the `trial-resources` capability, which specifies concurrency and per-trial reservations together with cluster placement, validation, thread limits and recording.
**Migration**: None for users: the same parameters (`max_concurrent_trials`, `resources_per_trial`) keep working; see `trial-resources` for the full behavior and the stricter validation.
