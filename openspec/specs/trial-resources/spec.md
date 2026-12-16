# trial-resources Specification

## Purpose

Controls how many trials of a session run at once, what compute each trial reserves, and how trials are placed on the machines of a cluster, so a session can use a cluster without oversubscribing any machine. All settings are search-estimator parameters, stored as given and validated when `fit` is called.

## Requirements

### Requirement: Configurable trial concurrency
The search estimator SHALL accept a maximum number of concurrent trials as a constructor parameter, defaulting to 4. At no time SHALL more trials of a session be running than this number.

#### Scenario: Concurrency of two
- **WHEN** a fresh search with `max_concurrent_trials=2` and `n_trials=10` is fitted
- **THEN** at no point are more than 2 of its trials running at once, and all 10 trials run

#### Scenario: Invalid concurrency
- **WHEN** a search with `max_concurrent_trials=0` is fitted
- **THEN** fitting fails with an error stating that it must be at least 1, and nothing is recorded

### Requirement: Per-trial resource reservation
The search estimator SHALL accept per-trial resources as a constructor parameter holding a whole-number CPU count of at least 1 and an optional memory amount, given in bytes or as a size string. Each trial SHALL reserve exactly these resources while it runs. When the parameter is not set, a trial SHALL reserve 1 CPU and no memory. Validation SHALL happen when `fit` is called, and the parameter's value SHALL remain as the user gave it.

#### Scenario: Trial reserves CPUs and memory
- **WHEN** a search with `resources_per_trial={"cpu": 2, "memory": "4GiB"}` is fitted
- **THEN** each running trial holds a reservation of 2 CPUs and 4294967296 bytes of memory, the cluster does not start another trial on a node lacking that much free capacity, and `get_params()` still returns `{"cpu": 2, "memory": "4GiB"}`

#### Scenario: Invalid resources
- **WHEN** a search is fitted with 0 CPUs per trial, a fractional CPU count such as 1.5, a negative memory amount, an unparseable memory size, or an unknown key such as `cpus`
- **THEN** fitting fails with an error naming the invalid key or value, and nothing is recorded

### Requirement: CPU-only reservations
The system SHALL reject any per-trial reservation of GPUs or of resources other than CPU and memory when `fit` is called.

#### Scenario: GPU requested
- **WHEN** a search with `resources_per_trial={"cpu": 1, "gpu": 1}` is fitted
- **THEN** fitting fails with an error stating that only CPU and memory are supported, and nothing is recorded

### Requirement: One node per trial, trials across nodes
Each trial SHALL run entirely on a single node of the cluster. Concurrent trials SHALL be placed on any node with enough free reserved capacity, so that a session uses more than one node when one node cannot hold all its concurrent trials.

#### Scenario: Trials spread over two nodes
- **WHEN** a search runs on a cluster of two nodes with 2 CPUs each, with `resources_per_trial={"cpu": 2}` and `max_concurrent_trials=2`
- **THEN** two trials run at the same time, one on each node, and neither trial uses resources on the other node

### Requirement: Training threads match reserved CPUs
Native thread pools (OpenMP and BLAS) used to train a trial's model SHALL be limited to the per-trial CPU count. The best estimator's refit and the models trained during promotion SHALL NOT be limited by it. The search SHALL NOT change the recorded config or the fitted best estimator's parameters to achieve this, and a thread count set explicitly on the estimator SHALL take precedence.

#### Scenario: Threads follow reservation
- **WHEN** a search with `resources_per_trial={"cpu": 3}` and an estimator that sets no thread count is fitted and promoted
- **THEN** every trial uses at most 3 native threads, the best estimator's refit and the promotion refits are not limited to 3, and the best estimator's parameters equal the best config with no thread setting added

#### Scenario: Explicit thread count kept
- **WHEN** the estimator sets its own thread count to 1 and the search reserves 3 CPUs per trial
- **THEN** every trial trains with 1 thread

### Requirement: Unset all-cores thread settings resolved per trial
An estimator whose unset thread setting resolves to using every core SHALL have that unset setting resolved to the trial's CPU count on the trial's internal clone only. This SHALL cover LightGBM's `n_jobs=None` (which LightGBM itself turns into an explicit all-cores `num_threads`) and XGBoost's `n_jobs=None`, and any other setting a step adapter's trial setup resolves. Explicit settings, the recorded config and the driver refits SHALL be unaffected.

#### Scenario: Unset LightGBM thread count follows the reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2}` and a LightGBM estimator whose `n_jobs` is left unset is fitted
- **THEN** every trial's LightGBM fit trains with 2 threads, while the best estimator's refit on the driver and the registered config keep `n_jobs` unset

#### Scenario: Unset XGBoost thread count follows the reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2}` and an XGBoost estimator whose `n_jobs` is left unset is fitted
- **THEN** every trial's XGBoost fit trains with 2 threads, while the best estimator's refit on the driver and the registered config keep `n_jobs` unset

### Requirement: Cluster selection
The search estimator SHALL accept an optional cluster address. When no cluster address is set, `fit` SHALL use the process's existing connection to the tuning engine if there is one. With no existing connection, it SHALL connect to the address parameter, else `RAY_ADDRESS`, else start a new local instance. With no address from either source, `fit` SHALL NOT join an existing cluster, even one this machine belongs to.

#### Scenario: Joining an existing cluster
- **WHEN** a search with `ray_address="auto"` is fitted on a machine that is part of a running cluster, in a process with no existing connection
- **THEN** its trials run on that cluster's nodes

#### Scenario: Address from the environment
- **WHEN** no cluster address is set on the search and `RAY_ADDRESS` names a running cluster that this machine belongs to
- **THEN** the session runs its trials on that cluster

#### Scenario: No address on a cluster node
- **WHEN** no cluster address is set on the search, `RAY_ADDRESS` is unset, and the machine is part of a running cluster, in a process with no existing connection
- **THEN** the session runs its trials on a new local instance on this machine only, and the parent run records that local instance's address

#### Scenario: Existing connection used
- **WHEN** the user has connected to a cluster with their own options before calling `fit`, and no cluster address is set on the search
- **THEN** the session runs its trials over that connection, and the parent run records that cluster's address

### Requirement: Explicit address conflicts with an existing connection
When a cluster address is set and the process already has a connection to the tuning engine that the search did not make for that same address, `fit` SHALL fail before anything is recorded instead of running on that connection.

#### Scenario: Address conflicting with an existing connection
- **WHEN** the user has connected to Ray themselves and a search with `ray_address="auto"` is fitted
- **THEN** fitting fails with an error naming the existing connection's address and suggesting `ray_address=None` or shutting down Ray first, and nothing is recorded

#### Scenario: Repeated fit with the same address
- **WHEN** a search with `ray_address="auto"` is fitted twice in the same process
- **THEN** the second fit reuses the connection the first fit made

### Requirement: Remote client connections rejected
A remote-client address (`ray://`), from the address parameter or `RAY_ADDRESS`, and an existing remote-client connection SHALL be rejected when `fit` is called, before anything is recorded.

#### Scenario: Remote client address rejected
- **WHEN** a search with `ray_address="ray://head:10001"` is fitted
- **THEN** fitting fails with an error suggesting running on a cluster node or submitting the script as a cluster job, and nothing is recorded

#### Scenario: Existing remote client connection rejected
- **WHEN** the process is already connected to a cluster through a `ray://` client connection and a search is fitted
- **THEN** fitting fails with the same error, and nothing is recorded

### Requirement: Infeasible reservations rejected before anything is recorded
Before the session records anything, `fit` SHALL check that at least one live node can fit one trial's CPU and memory reservation. If none can, `fit` SHALL fail with an error stating the request and the most CPUs and the most memory available on any live node.

#### Scenario: Request larger than any node
- **WHEN** every node has 8 CPUs and a search with `resources_per_trial={"cpu": 16}` is fitted
- **THEN** fitting fails promptly with an error naming 16 requested CPUs and 8 as the most CPUs on any node, and no experiment or parent run is created

### Requirement: Resources recorded
The parent run SHALL record the maximum concurrent trials, the resolved per-trial CPU count and memory, and the address of the cluster actually connected to, as reported by the tuning engine after connecting, including when an existing connection was reused. Each child run SHALL record the identifier of the node it ran on, as reported by the trial itself; a trial that failed before reporting any result SHALL record the node as unknown.

#### Scenario: Placement visible after a session
- **WHEN** a session ran trials on two different nodes
- **THEN** its parent run records the concurrency and per-trial resources, and each child run records the node ID that trial ran on, with two distinct node IDs across the child runs

#### Scenario: Trial failing before its first report
- **WHEN** a trial fails before reporting any result
- **THEN** its child run records the node as unknown

### Requirement: Shared trial storage warning
When more than one live node is present and the trial-results storage is unset or uses local storage (a plain path or `file:` URI), `fit` SHALL emit a warning and record it on the parent run, and SHALL continue the session.

#### Scenario: Two nodes with local trial storage
- **WHEN** a search with no trial-results storage set is fitted on a cluster with two live nodes
- **THEN** a warning about non-shared trial storage is emitted and recorded on the parent run, and the session completes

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
