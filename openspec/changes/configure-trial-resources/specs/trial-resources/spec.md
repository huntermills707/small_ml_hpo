# Spec Delta

## Purpose

Controls how many trials of a session run at once, what compute each trial reserves, and how trials are placed on the machines of a cluster, so a session can use a cluster without oversubscribing any machine.

## ADDED Requirements

### Requirement: Configurable trial concurrency
The system SHALL accept a maximum number of concurrent trials, set in the user config or on the command line, with a command-line value overriding the user config. At no time SHALL more trials of a session be running than this number. When unset, the maximum SHALL be 4.

#### Scenario: Concurrency of two
- **WHEN** a fresh session runs with a maximum of 2 concurrent trials and a budget of 10
- **THEN** at no point are more than 2 of its trials running at once, and all 10 trials run

#### Scenario: Invalid concurrency
- **WHEN** a session is started with a maximum of 0 concurrent trials
- **THEN** the session is rejected with an error stating that it must be at least 1, and nothing is recorded

### Requirement: Per-trial resource reservation
The system SHALL accept, per trial, a whole-number CPU count of at least 1 and an optional memory amount, set in the user config or on the command line. Each trial SHALL reserve exactly these resources while it runs. When unset, a trial SHALL reserve 1 CPU and no memory.

#### Scenario: Trial reserves CPUs and memory
- **WHEN** a session runs with 2 CPUs and 4 GiB of memory per trial
- **THEN** each running trial holds a reservation of 2 CPUs and 4 GiB of memory, and the cluster does not start another trial on a node lacking that much free capacity

#### Scenario: Memory given as a size
- **WHEN** the command line sets memory per trial to `4GiB`
- **THEN** each trial reserves 4294967296 bytes of memory

#### Scenario: Invalid resources
- **WHEN** a session is started with 0 CPUs per trial, a fractional CPU count such as 1.5, a negative memory amount, or an unparseable memory size
- **THEN** the session is rejected with an error naming the invalid value, and nothing is recorded

### Requirement: CPU-only reservations
The system SHALL reject any per-trial reservation of GPUs or of resources other than CPU and memory.

#### Scenario: GPU requested
- **WHEN** the user config's per-trial resources include a GPU count
- **THEN** the session is rejected with an error stating that only CPU and memory are supported, and nothing is recorded

### Requirement: One node per trial, trials across nodes
Each trial SHALL run entirely on a single node of the cluster. Concurrent trials SHALL be placed on any node with enough free reserved capacity, so that a session uses more than one node when one node cannot hold all its concurrent trials.

#### Scenario: Trials spread over two nodes
- **WHEN** a session runs on a cluster of two nodes with 2 CPUs each, with 2 CPUs per trial and a maximum of 2 concurrent trials
- **THEN** two trials run at the same time, one on each node, and neither trial uses resources on the other node

### Requirement: Training threads match reserved CPUs
Each trial's model training, and every model trained during promotion (training-length runs and refits), SHALL use as many threads as the per-trial CPU count. A thread count set explicitly in the fixed model parameters SHALL take precedence.

#### Scenario: Threads follow reservation
- **WHEN** a session runs with 3 CPUs per trial and the fixed parameters set no thread count
- **THEN** every trial and every model trained during promotion uses 3 threads

#### Scenario: Explicit thread count kept
- **WHEN** the fixed parameters set 1 thread and the session reserves 3 CPUs per trial
- **THEN** every trial trains with 1 thread

### Requirement: Cluster selection
The system SHALL accept an optional cluster address, set in the user config, on the command line, or through the tuning engine's standard address environment variable (`RAY_ADDRESS`). When none of these gives an address, the session SHALL run on a cluster local to the machine that starts it. The session SHALL run from a machine that is part of the cluster; remote-client addresses (`ray://`) SHALL be rejected.

#### Scenario: Joining an existing cluster
- **WHEN** a session is started with cluster address `auto` on a machine that is part of a running cluster
- **THEN** its trials run on that cluster's nodes

#### Scenario: Address from the environment
- **WHEN** no cluster address is configured and `RAY_ADDRESS` names a running cluster that this machine belongs to
- **THEN** the session runs its trials on that cluster

#### Scenario: Remote client address rejected
- **WHEN** a session is started with cluster address `ray://head:10001`
- **THEN** the session is rejected with an error suggesting running on a cluster node or submitting the session as a cluster job, and nothing is recorded

### Requirement: Infeasible reservations rejected before anything is recorded
Before the session records anything, the system SHALL check that at least one live node can fit one trial's CPU and memory reservation. If none can, the session SHALL be rejected with an error stating the request and the largest node's capacity.

#### Scenario: Request larger than any node
- **WHEN** every node has 8 CPUs and a session requests 16 CPUs per trial
- **THEN** the session is rejected with an error naming 16 requested CPUs and 8 available on the largest node, and no parent run is created

### Requirement: Resources recorded
The parent run SHALL record the maximum concurrent trials, the per-trial CPU count and memory, and the cluster address used. Each child run SHALL record the node it ran on.

#### Scenario: Placement visible after a session
- **WHEN** a session ran trials on two different nodes
- **THEN** its parent run records the concurrency and per-trial resources, and each child run records the node that trial ran on
