## MODIFIED Requirements

### Requirement: Per-trial resource reservation
The search estimator SHALL accept per-trial resources as a constructor parameter holding a whole-number CPU count of at least 1, an optional memory amount, given in bytes or as a size string, and an optional GPU count. Each trial SHALL reserve exactly these resources while it runs. When the parameter is not set, a trial SHALL reserve 1 CPU, no memory and no GPU. Validation SHALL happen when `fit` is called, and the parameter's value SHALL remain as the user gave it.

#### Scenario: Trial reserves CPUs and memory
- **WHEN** a search with `resources_per_trial={"cpu": 2, "memory": "4GiB"}` is fitted
- **THEN** each running trial holds a reservation of 2 CPUs, 4294967296 bytes of memory and no GPU, the cluster does not start another trial on a node lacking that much free capacity, and `get_params()` still returns `{"cpu": 2, "memory": "4GiB"}`

#### Scenario: Invalid resources
- **WHEN** a search is fitted with 0 CPUs per trial, a fractional CPU count such as 1.5, a negative memory amount, an unparseable memory size, or an unknown key such as `cpus`
- **THEN** fitting fails with an error naming the invalid key or value, and nothing is recorded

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

## ADDED Requirements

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

## REMOVED Requirements

### Requirement: CPU-only reservations
**Reason**: Trials can now reserve GPUs. Resources other than CPU, memory and GPU are still rejected under "Per-trial resource reservation" (unknown keys).
**Migration**: A search that passed a `gpu` key used to fail at `fit`; it now reserves GPUs. Searches without a `gpu` key change in two ways. Trials on GPU nodes no longer see GPUs they did not reserve, so torch or Keras estimators that silently used a node's GPU now train on CPU. And a recognised GPU device setting without a GPU reservation now fails at `fit` instead of inside the trials.
