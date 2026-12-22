## MODIFIED Requirements

### Requirement: Adapter trial setup
A step adapter SHALL be able to prepare a trial's estimator before training, given the trial's reserved resources: its CPU count and its GPU count. That preparation SHALL apply only to the trial's own clone, inside the trial; it SHALL NOT change the recorded config, the best estimator's refit or promotion refits, and the system SHALL NOT call it for models the driver trains.

#### Scenario: Setup confined to the trial
- **WHEN** an adapter's trial setup sets a thread count on the trial's estimator
- **THEN** each trial trains with that thread count, while the recorded config and the best estimator's parameters do not contain it

#### Scenario: Setup sees the GPU reservation
- **WHEN** a search with `resources_per_trial={"cpu": 2, "gpu": 1}` uses a registered adapter whose trial setup records the GPU count it receives
- **THEN** every trial's setup receives a GPU count of 1 and a CPU count of 2

#### Scenario: Driver refit not limited by trial setup
- **WHEN** a session reserving 3 CPUs and 1 GPU per trial uses an XGBoost estimator whose `n_jobs` is left unset, and the best estimator is refit
- **THEN** the refit is not limited to 3 threads, and the best estimator's parameters keep `n_jobs` unset

### Requirement: Reference neural-net recipes
The project SHALL ship reference recipes that make a skorch net and a scikeras model satisfy the step protocol, with one epoch per step and the wrapper's own validation split and early stopping disabled while stepping. Both recipes SHALL pass the conformance check in continuous integration against the exact versions in the committed dependency lockfile. The skorch recipe SHALL implement the protocol's device method and leave its device unset by default.

#### Scenario: Recipe epoch equivalence
- **WHEN** either recipe trains for N protocol steps with a fixed seed
- **THEN** its result equals an ordinary fit of the corresponding library estimator configured for N epochs with the same seed

#### Scenario: Recipes verified
- **WHEN** continuous integration runs with the neural-net extras installed from the committed dependency lockfile
- **THEN** the skorch and scikeras recipes each pass the conformance check and their epoch-equivalence tests, and a holdout search with pruning runs a short session with each

#### Scenario: Skorch recipe trains on the reserved GPU
- **WHEN** a holdout search with pruning and `resources_per_trial={"cpu": 2, "gpu": 1}` runs the skorch recipe with its device left unset, on a node with a GPU and a CUDA-enabled torch
- **THEN** every trial trains the net on the GPU, and the best estimator's parameters keep the device unset

#### Scenario: Skorch recipe on CPU by default
- **WHEN** the skorch recipe with its device left unset is fitted outside a GPU session
- **THEN** it trains on CPU, exactly as an ordinary skorch net with `device="cpu"` would

## ADDED Requirements

### Requirement: Adapter device resolution
A step adapter SHALL be able to resolve an estimator's device, given whether a GPU is available, by returning parameter settings that the system applies to a clone. The settings SHALL decide the device on their own, so that further clones keep it. An adapter without device resolution SHALL leave the estimator as configured. The built-in XGBoost adapter SHALL resolve devices; the built-in LightGBM adapter SHALL NOT.

#### Scenario: XGBoost resolution with a GPU
- **WHEN** the XGBoost adapter resolves an estimator whose `device` is unset, with a GPU available
- **THEN** it returns settings that set `device` to `cuda`

#### Scenario: XGBoost resolution without a GPU
- **WHEN** the XGBoost adapter resolves an estimator with `device="cuda"`, with no GPU available
- **THEN** it returns settings that set `device` to `cpu`

#### Scenario: Explicit setting kept with a GPU
- **WHEN** the XGBoost adapter resolves an estimator with `device="cpu"`, with a GPU available
- **THEN** it returns no settings

#### Scenario: Resolution survives cloning in a trial
- **WHEN** a cross-validated trial reserving 1 GPU clones its resolved estimator for each fold
- **THEN** every fold trains on the GPU

### Requirement: Device resolution for every final estimator
The system SHALL match a step adapter to the final estimator of every session that reserves GPUs, whether that estimator is bare or a pipeline's final step and whether the session trains step-wise or not. When an adapter matches, the system SHALL use its device resolution in the trials and for models the driver trains. When none matches in a session that does not train step-wise, the session SHALL proceed with the estimator as configured.

#### Scenario: Unmatched estimator in a single-fit session
- **WHEN** a cross-validated search reserving 1 GPU per trial is fitted with an estimator no step adapter matches
- **THEN** the session runs, and every trial trains the estimator as configured

#### Scenario: Bare protocol estimator in a cross-validated search
- **WHEN** a cross-validated search with `resources_per_trial={"cpu": 2, "gpu": 1}` is fitted with the bare skorch recipe estimator, its device left unset, on a node with a GPU and a CUDA-enabled torch
- **THEN** every trial trains the net on the GPU, and no child run records a device warning

### Requirement: Protocol device method
A step-protocol estimator SHALL be able to provide a device method that takes whether a GPU is available and returns the parameter settings to apply to a clone, possibly none. The system SHALL call it only in sessions that reserve GPUs: with a GPU available in every trial, and for driver training according to whether the driver sees a GPU. An estimator without the method SHALL be trained as configured.

#### Scenario: Method called only in GPU sessions
- **WHEN** a protocol estimator provides the device method, and one search reserves 1 GPU per trial while another reserves none
- **THEN** the method is called with a GPU available once per trial in the first search, and never in the second

#### Scenario: Driver without a GPU
- **WHEN** a session reserving 1 GPU per trial with a protocol estimator providing the device method is refit on a driver that sees no GPU
- **THEN** the method is called for the refit with no GPU available, and the refit applies the settings it returns

#### Scenario: Estimator without the method
- **WHEN** a protocol estimator without the device method runs in a search that reserves 1 GPU per trial
- **THEN** every trial trains as the estimator is configured
