# Proposal

## Why

Trials can reserve only CPU and memory today: any `gpu` request is rejected when `fit` is called. Users with GPU nodes in their Ray cluster cannot use them for XGBoost or neural-net estimators, even though the step adapters left room for device placement. The search already submits to a Ray cluster without configuring it. Support for GPUs should stay within that boundary: use the GPUs a cluster advertises, without setting them up.

## What Changes

- **GPU reservations:** `resources_per_trial` accepts a `gpu` key: 0, a fraction below 1 so that several trials can share one GPU, or a whole number. The default stays 0. The "CPU-only reservations" requirement is removed.
- **Feasibility check:** it looks for one live node that can fit a trial's CPU, memory and GPU request together. Its error reports the most GPUs on any node only when GPUs were requested.
- **Device visibility:** every trial sees exactly the GPUs Ray assigned to it, and a trial without a GPU sees none, whatever the cluster's own visibility settings. **BREAKING** for searches without `gpu`: torch or Keras trials that silently used a node's GPU now train on CPU.
- **Recognised GPU settings:** XGBoost `device`, LightGBM `device_type`/`device` and the skorch recipe's `device`. Using one without a GPU reservation (on the estimator, in the search space or in the defaults) fails at `fit`. **BREAKING**: such sessions used to start.
- **Device resolution:** step adapters gain a parameter-only device resolution, separate from the trial-only `prepare_trial`. It applies to every final estimator in GPU sessions (bare or in a pipeline, step-wise or not):
  - XGBoost resolves an unset `device` to the GPU.
  - Step-protocol estimators may provide a `device_params` method, which the skorch recipe implements (its default `device` becomes unset).
  - Keras relies on device visibility.
  - LightGBM stays on CPU.

  Explicit settings take precedence.
- **Training on the driver:** in GPU sessions, every model the driver trains (best-estimator refit, promotion refits, promotion's training-length run) uses a GPU when the driver has one and CPU otherwise, falling back from explicit GPU settings with a warning. The best estimator's parameters and the recorded config never change, and the trained models stay usable for `predict`, `score` and `promote`. Where the weights end up is unspecified.
- **Recording:**
  - The parent run records the per-trial GPU count and the device resolved for refits and promotion refits.
  - Each child run records the effective device per library, with a warning when a trial reserved a GPU but trained on CPU.
- **Test host:** an opt-in `torch-cuda` extra, conflicting with `torch`, gives the GPU test host a locked, CUDA-enabled torch.
- **Documentation:** it states what the cluster must provide (GPU drivers, CUDA builds of the libraries on workers) and that sharing a GPU is not memory-isolated; choosing a share is up to the user.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `trial-resources`:
  - Changes to per-trial reservation (adds `gpu`), the feasibility check and resource recording.
  - Removes CPU-only reservations.
  - Adds GPU reservation values, trial device visibility, GPU device settings and their rejection without a reservation, device resolution in trials, the driver training device, usability of models trained on the driver, refit device recording and effective-device recording.
- `step-adapters`:
  - Changes to adapter trial setup (it receives the GPU count and never runs for driver training) and the reference recipes (skorch implements the device method).
  - Adds adapter device resolution, device resolution for every final estimator, and the protocol `device_params` method.

## Impact

- **Code:**
  - `search.py`: validation, the GPU-setting check, adapter resolution for any final estimator, driver device at refit.
  - `cluster.py`: `check_feasible`.
  - `trainable.py`: `CUDA_VISIBLE_DEVICES`, device resolution, device snapshot.
  - `stepwise.py`: `resolve_device`, `finalize_device`, the protocol `device_params`, the XGBoost adapter.
  - `promotion.py`: driver device for refits and the length probe.
  - `tuning.py`: forwards the GPU reservation.
  - `tracking.py`: new parameters.
  - `recipes/skorch_step.py`: implements `device_params`.
- **Tests:**
  - Unit tests in plain `pytest`.
  - Fake-GPU Ray tests marked `slow`.
  - A new `gpu` marker for real-device tests on a bare-metal GPU host, excluded by default and from GitHub-hosted CI.
  - Existing tests that expect `gpu` to be rejected flip.
  - The kind/KubeRay environment gains an opt-in GPU mode (`deploy/kind/up.sh --gpu`) with a `k8s` test of GPU trials on worker pods, and `deploy/kind/test-remote.sh` runs the `gpu` and `k8s` tests on a remote GPU host.
- **Dependencies:**
  - No new required dependencies.
  - A new optional `torch-cuda` extra with its own PyTorch CUDA index, declared as conflicting with `torch` in uv.
  - GPU builds on a user's workers remain the cluster's responsibility.
- **Out of scope:**
  - LightGBM GPU training.
  - Configuring cluster GPU resources.
  - Capping GPU memory per trial.
  - Remote GPU refits.
  - Spreading one model across several GPUs.
