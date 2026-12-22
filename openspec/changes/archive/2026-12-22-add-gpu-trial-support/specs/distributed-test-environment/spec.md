## ADDED Requirements

### Requirement: GPU mode of the environment
The bring-up command SHALL offer an opt-in GPU mode that makes the host's NVIDIA GPUs schedulable to the environment's worker pods and builds the project image with CUDA-enabled libraries. Without the option, the environment SHALL need no GPU, NVIDIA software or CUDA library. Bringing up an environment that already has GPUs SHALL keep them.

#### Scenario: GPUs schedulable
- **WHEN** the environment is brought up in GPU mode on a prepared host with two GPUs
- **THEN** the cluster's node advertises two allocatable GPUs, and a worker pod that reserves one is advertised to Ray with one GPU

#### Scenario: Host not prepared
- **WHEN** GPU mode is requested and the environment's node sees no GPU
- **THEN** the bring-up fails with a message naming the host setup

#### Scenario: Existing environment without GPUs
- **WHEN** GPU mode is requested while an environment brought up without it is running
- **THEN** the bring-up fails, says that the environment must be recreated, and leaves it unchanged

### Requirement: GPU trials verified on Kubernetes
The environment's tests SHALL verify that trials reserving GPUs, whole and fractional, train on the GPUs of worker pods while the driver runs on a pod without one. The test SHALL be skipped when the cluster has too few schedulable GPUs, unless GPUs are declared required, in which case it SHALL fail.

#### Scenario: Whole and fractional GPU trials
- **WHEN** searches reserving `gpu: 1` with XGBoost and with the skorch recipe, and `gpu: 0.5` with XGBoost, run on two workers with one GPU each
- **THEN** every child run records that its model trained on `cuda`, each search's trials ran on both workers, and each parent run records `refit_device` as `cpu`

#### Scenario: No GPUs in the cluster
- **WHEN** the environment tests run on an environment brought up without GPU mode
- **THEN** the GPU test is reported as skipped and the other tests run as before
