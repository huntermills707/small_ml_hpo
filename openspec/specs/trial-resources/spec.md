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
The search estimator SHALL accept per-trial resources as a constructor parameter holding a whole-number CPU count of at least 1, an optional memory amount, given in bytes or as a size string, and an optional GPU count. Each trial SHALL reserve exactly these resources while it runs. When the parameter is not set, a trial SHALL reserve 1 CPU, no memory and no GPU. Validation SHALL happen when `fit` is called, and the parameter's value SHALL remain as the user gave it.

#### Scenario: Trial reserves CPUs and memory
- **WHEN** a search with `resources_per_trial={"cpu": 2, "memory": "4GiB"}` is fitted
- **THEN** each running trial holds a reservation of 2 CPUs, 4294967296 bytes of memory and no GPU, the cluster does not start another trial on a node lacking that much free capacity, and `get_params()` still returns `{"cpu": 2, "memory": "4GiB"}`

#### Scenario: Invalid resources
- **WHEN** a search is fitted with 0 CPUs per trial, a fractional CPU count such as 1.5, a negative memory amount, an unparseable memory size, or an unknown key such as `cpus`
- **THEN** fitting fails with an error naming the invalid key or value, and nothing is recorded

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
Before the session records anything, `fit` SHALL check that at least one live node can fit one trial's CPU, memory and GPU reservation together. If none can, `fit` SHALL fail with an error stating the request and the most CPUs and the most memory available on any live node, and, when the request includes a GPU, the most GPUs available on any live node.

#### Scenario: Request larger than any node
- **WHEN** every node has 8 CPUs and a search with `resources_per_trial={"cpu": 16}` is fitted
- **THEN** fitting fails promptly with an error naming 16 requested CPUs and 8 as the most CPUs on any node, the error does not mention GPUs, and no experiment or parent run is created

#### Scenario: GPU requested on a cluster without GPUs
- **WHEN** no live node advertises a GPU and a search with `resources_per_trial={"cpu": 1, "gpu": 1}` is fitted
- **THEN** fitting fails promptly with an error naming 1 requested GPU and 0 as the most GPUs on any node, and no experiment or parent run is created

#### Scenario: GPUs and CPUs on different nodes
- **WHEN** a cluster has one node with 16 CPUs and no GPU and another with 4 CPUs and 2 GPUs, and a search with `resources_per_trial={"cpu": 8, "gpu": 1}` is fitted
- **THEN** fitting fails with an error stating that no live node has both, naming 16 as the most CPUs and 2 as the most GPUs on any node

### Requirement: Resources recorded
The parent run SHALL record the maximum concurrent trials, the resolved per-trial CPU count, memory and GPU count, and the address of the cluster actually connected to, as reported by the tuning engine after connecting, including when an existing connection was reused. Each child run SHALL record the identifier of the node it ran on, as reported by the trial itself; a trial that failed before reporting any result SHALL record the node as unknown.

#### Scenario: Placement visible after a session
- **WHEN** a session ran trials on two different nodes
- **THEN** its parent run records the concurrency and per-trial resources, and each child run records the node ID that trial ran on, with two distinct node IDs across the child runs

#### Scenario: GPU reservation recorded
- **WHEN** a session with `resources_per_trial={"cpu": 2, "gpu": 0.5}` completes
- **THEN** its parent run records 2 CPUs and 0.5 GPUs per trial

#### Scenario: CPU-only reservation recorded
- **WHEN** a session with `resources_per_trial={"cpu": 2}` completes
- **THEN** its parent run records 0 GPUs per trial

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

### Requirement: GPU reservation values
The per-trial GPU count SHALL be a finite number that is not a boolean: 0, a fraction from 0.0001 up to but not including 1 with at most four decimal places, or a whole number of at least 1. A fraction `f` SHALL let up to `floor(1 / f)` trials share one GPU. When the GPU count is omitted, a trial SHALL reserve no GPU. Any other value SHALL fail when `fit` is called, before anything is recorded.

#### Scenario: Trial reserves a GPU
- **WHEN** a search with `resources_per_trial={"cpu": 4, "gpu": 1}` and `max_concurrent_trials=4` is fitted on a cluster whose only node has 12 CPUs and 2 GPUs
- **THEN** each running trial holds a reservation of 4 CPUs and 1 GPU, and at no point are more than 2 of its trials running at once

#### Scenario: Trials share a GPU
- **WHEN** a search with `resources_per_trial={"cpu": 2, "gpu": 0.4}` and `max_concurrent_trials=4` is fitted on a cluster whose only node has 12 CPUs and 1 GPU
- **THEN** up to 2 trials run at once on that GPU

#### Scenario: Invalid GPU count
- **WHEN** a search is fitted with a GPU count of -1, 1.5, 0.00001, `True`, `"1"`, NaN or infinity
- **THEN** fitting fails with an error naming the `gpu` value, and nothing is recorded

### Requirement: Trial device visibility
Each trial process SHALL see exactly the GPUs reserved for that trial and no others, before its estimator is loaded, whatever the cluster's own GPU-visibility settings. A trial that reserves no GPU SHALL see no GPU. This SHALL hold for libraries that select GPUs through the standard CUDA device-visibility setting.

#### Scenario: Trial without a GPU reservation on a GPU node
- **WHEN** a search with `resources_per_trial={"cpu": 2}` runs a torch-based estimator on a node with 2 GPUs
- **THEN** inside every trial torch sees no CUDA device, and the trial trains on CPU

#### Scenario: Trial sees only its own GPU
- **WHEN** a search with `resources_per_trial={"cpu": 4, "gpu": 1}` runs two trials at once on a node with 2 GPUs
- **THEN** each trial sees exactly one CUDA device, and the two trials use different physical GPUs

### Requirement: GPU device settings
The system SHALL recognise these estimator settings as GPU device settings: XGBoost's `device` with a value of `cuda` or `gpu`, with or without a device ordinal; LightGBM's `device_type` or `device` with a value of `gpu` or `cuda`; and the `device` of the skorch reference recipe holding a CUDA device. Recognition SHALL apply to the estimator, to every step of a pipeline and to nested estimators.

#### Scenario: XGBoost aliases recognised
- **WHEN** an XGBoost estimator sets `device` to `cuda`, `cuda:1`, `gpu` or `gpu:0`
- **THEN** each value is recognised as a GPU device setting

#### Scenario: Pipeline step recognised
- **WHEN** a pipeline's final LightGBM step sets `device_type="cuda"`
- **THEN** that setting is recognised as a GPU device setting

### Requirement: GPU device settings without a GPU reservation rejected
When the search reserves no GPU per trial, `fit` SHALL fail before anything is recorded if a recognised GPU device setting appears on the configured estimator, as a value in the search space, or in the search's parameter defaults. The error SHALL name the parameter and suggest a GPU reservation.

#### Scenario: CUDA device with a CPU-only reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2}` and an XGBoost estimator with `device="cuda"` is fitted
- **THEN** fitting fails with an error naming the `device` parameter and suggesting `"gpu"` in `resources_per_trial`, and nothing is recorded

#### Scenario: GPU device in the search space
- **WHEN** a search with no GPU reservation searches XGBoost's `device` over `["cpu", "cuda"]`
- **THEN** fitting fails with the same error, and nothing is recorded

### Requirement: Unset device resolved per trial
In a trial that reserves a GPU, a final estimator whose device setting is left unset SHALL be set to use the GPU on the trial's own clone, where its step adapter supports device resolution. This SHALL apply in step-wise and single-fit sessions, for bare final estimators and for pipeline finals. Explicit device settings, the recorded config and the best estimator's parameters SHALL be unaffected.

#### Scenario: XGBoost trial placed on the GPU
- **WHEN** a holdout search with pruning, `resources_per_trial={"cpu": 2, "gpu": 1}` and an XGBoost estimator whose `device` is left unset is fitted
- **THEN** every trial's XGBoost fit trains on the GPU, and the registered config and the best estimator's parameters keep `device` unset

#### Scenario: Single-fit XGBoost trial placed on the GPU
- **WHEN** a cross-validated search with `resources_per_trial={"cpu": 2, "gpu": 1}` and a bare XGBoost estimator whose `device` is left unset is fitted
- **THEN** every fold of every trial trains on the GPU

#### Scenario: Explicit CPU device kept
- **WHEN** an XGBoost estimator sets `device="cpu"` and the search reserves 1 GPU per trial
- **THEN** every trial trains on CPU

### Requirement: Driver training device
In a session that reserves GPUs per trial, every model the driver trains for an estimator whose step adapter supports device resolution SHALL use a GPU when the driver sees one and CPU otherwise: the best estimator's refit, promotion refits and any training-length run promotion needs. An explicit GPU device setting on a driver with no GPU SHALL fall back to CPU with a warning. Other estimators SHALL train as configured.

#### Scenario: Driver without a GPU
- **WHEN** a session with `resources_per_trial={"cpu": 2, "gpu": 1}` and an XGBoost estimator whose `device` is left unset is fitted and promoted from a driver that sees no GPU
- **THEN** the best estimator's refit and the promotion refits train on CPU

#### Scenario: Driver with a GPU
- **WHEN** the same session is fitted and promoted from a driver that sees a GPU
- **THEN** the best estimator's refit and the promotion refits train on that GPU

#### Scenario: Explicit CUDA device on a driver without a GPU
- **WHEN** an XGBoost estimator sets `device="cuda"`, trials reserve 1 GPU, and the driver sees no GPU
- **THEN** the refits train on CPU, and a warning naming the fallback is emitted and recorded on the parent run

#### Scenario: Training-length run for an untried champion
- **WHEN** a step-wise session reserving 1 GPU per trial is promoted from a driver that sees no GPU, and the champion's config was not tried in this session
- **THEN** the run that determines the champion's training length trains on CPU, as does the champion's refit

#### Scenario: CPU-only session on a GPU driver
- **WHEN** a session that reserves no GPU per trial is fitted from a driver that sees a GPU
- **THEN** the system resolves no device for the refits, and each library uses its own default device

### Requirement: Driver-trained models stay usable
Driver training on a GPU SHALL NOT change the best estimator's parameters or the registered config. After it, prediction, scoring and promotion with the best estimator, and prediction with the promoted model, SHALL work in the driver process. The device on which a fitted model's weights reside is unspecified.

#### Scenario: Predict after a GPU refit
- **WHEN** a session reserving 1 GPU per trial is fitted from a driver that sees a GPU, with a skorch recipe estimator whose device is left unset
- **THEN** `predict`, `score` and `promote` succeed, and the best estimator's parameters keep the device unset

#### Scenario: XGBoost after an explicit-device fallback
- **WHEN** an XGBoost estimator sets `device="cuda"`, the refit fell back to CPU on a driver without a GPU, and the best estimator is then used to predict
- **THEN** prediction succeeds on CPU, and the best estimator's parameters still show `device="cuda"`

### Requirement: Driver training device recorded
Whenever the best estimator is refit, the parent run SHALL record the device the system resolved for it: GPU, CPU, or none when the system resolved no device. Each promotion SHALL record, on the same parent run, the device resolved for its refits in the same way. A search fitted without refit SHALL record no refit device.

#### Scenario: Refit device recorded
- **WHEN** a session reserving 1 GPU per trial with an XGBoost estimator is fitted from a driver without a GPU
- **THEN** its parent run records the refit device as CPU

#### Scenario: No device resolved
- **WHEN** a CPU-only session is fitted with refit enabled
- **THEN** its parent run records that no refit device was resolved

#### Scenario: No refit
- **WHEN** a search with `refit=False` is fitted
- **THEN** its parent run records no refit device

### Requirement: Effective trial device recorded
Each child run SHALL record, for every library in the trial whose device it can determine, that device as CPU, GPU or unknown. When the trial reserved a GPU, at least one library recorded CPU and none recorded GPU, the child run SHALL record a warning naming the GPU reservation, and the trial SHALL continue. A trial that failed before reporting any result SHALL record its device as unknown.

#### Scenario: GPU trial recorded
- **WHEN** an XGBoost trial reserving 1 GPU trains on the GPU
- **THEN** its child run records XGBoost's device as GPU and no device warning

#### Scenario: GPU reserved but unused
- **WHEN** a LightGBM trial reserves 1 GPU and trains on CPU
- **THEN** its child run records LightGBM's device as CPU and a warning that the trial reserved 1 GPU but trained on CPU

#### Scenario: Nothing determinable
- **WHEN** a trial reserving 1 GPU trains an estimator from a library whose device the system cannot determine
- **THEN** its child run records no device warning

#### Scenario: Pruned trial retains its device
- **WHEN** a step-wise trial has reported at least one training step and is then pruned
- **THEN** its child run records the devices from its last landed step report
