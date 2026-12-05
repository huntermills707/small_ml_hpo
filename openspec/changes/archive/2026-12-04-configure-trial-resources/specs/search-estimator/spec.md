## REMOVED Requirements

### Requirement: Trial concurrency and resources
**Reason**: Moved to the `trial-resources` capability, which specifies concurrency and per-trial reservations together with cluster placement, validation, thread limits and recording.
**Migration**: The same parameters (`max_concurrent_trials`, `resources_per_trial`) remain, with stricter validation (see `trial-resources`). Callers must pass a whole-number `cpu` and drop resource keys other than `cpu` and `memory` (fractional CPUs, `gpu` and custom resources are rejected). Sessions no longer join a `ray start` cluster on the same machine implicitly: pass `ray_address="auto"` or set `RAY_ADDRESS` to keep doing so.
