# Design

## Context

See proposal.md (Why) for the motivation. The requirements are in `specs/trial-resources` and `specs/step-adapters`.

Current state, as relevant here:

- **Resource validation:** `search.py` `_validate_resources` rejects a `gpu` key, and `_resolve_resources` returns `{"cpu", "memory"}`. `tuning.py` passes that dict to `tune.with_resources`, which already forwards a `gpu` key to Ray.
- **Feasibility:** `cluster.check_feasible` scans `ray.nodes()` for one alive node with enough `CPU` and `memory`.
- **Trial setup:** `trainable.run_trial` sets the OpenMP/MKL/OpenBLAS variables before unpickling the estimator. It resolves unset `n_jobs` for LightGBM and XGBoost (`_resolve_trial_thread_settings`), then calls `step_adapter.prepare_trial(final, {"cpu": n})`. The built-in adapters' `prepare_trial` reads `resources["cpu"]` and resolves threads.
- **Adapter resolution:** `search.py` gets the step adapter only from `StepwisePipeline.resolve_step_adapter`. A bare estimator, or one in a plain `Pipeline`, has no adapter.
- **Training on the driver:** the driver trains three kinds of model outside Ray: the best-estimator refit (`search.py`), promotion refits (`promotion._refit_champion`), and, for a step-wise champion config not tried in this session, a training-length probe (`promotion._champion_training_length`).
- **Ray 2.60.1:**
  - Ray sets `CUDA_VISIBLE_DEVICES` to the assigned device IDs (for example `1`, not a renumbered `0`) only for tasks with GPUs.
  - Since `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO` defaults to off, a task with 0 GPUs inherits whatever the worker process had.
  - Setting `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES` stops Ray from setting the variable at all.
  - Ray itself accepts `num_gpus=1.5`, and rejects positive fractions below 0.0001 only inside `tuner.fit()`.
- **Libraries:**
  - XGBoost 3.4.1's scikit-learn `device` defaults to `None` (native default `cpu`). It accepts `cpu`, `cuda`, `cuda:<n>`, `gpu` and `gpu:<n>`, and falls back to CPU with a warning when no GPU is visible.
  - `set_params` on a fitted XGBoost estimator pushes parameters into its booster (`sklearn.py:1102-1105`).
  - skorch moves inputs to `self.device`, and leaves them where they are when `device=None` (`net.py:1683`, `utils.py:191`).
  - torch 2.15 treats `CUDA_VISIBLE_DEVICES=""` as zero devices, and caches device visibility the first time it checks.
- **Lockfile:** `uv.lock` pins `torch 2.15.0+cpu` from the explicit `pytorch-cpu` index. On a single bare-metal host the driver and the Ray workers share that environment.

Constraints:

1. **Submit, don't configure.** GPUs are whatever the cluster advertises as Ray's `GPU` resource. Drivers, CUDA and GPU builds of libraries on the workers are cluster prerequisites.
2. **Placement never changes the recorded config or the best estimator's parameters.** This is the rule the thread work already follows.

## Goals / Non-Goals

**Goals:**
- Device resolution follows the same pattern as thread resolution: it applies to clones, explicit settings take precedence, and everything is recorded.
- One code path works on any cluster that advertises `GPU`, including a single host started with `ray start --head`.
- Scheduling and resolution logic can be tested on CPU-only machines. Only real-device behaviour needs a GPU host.

**Non-Goals:**
- Selecting GPUs by model (`accelerator_type`) or handling clusters with mixed GPU types.
- Spreading one model across several GPUs. A trial may reserve 2 GPUs, but adapters place it on the first one (`cuda`).
- Capping GPU memory per trial. Sharing a GPU is the user's judgement call (see Risks).
- TensorFlow. It has been sunset, so nothing here supports or tests it; Keras runs on the torch or JAX backend.
- Promising which device a fitted model's weights live on. Users convert artifacts (to ONNX, for example) for deployment.

## Decisions

### D1: The GPU count rule is our own policy, stricter than Ray's

Accepted values are 0, fractions in `[0.0001, 1)` with at most four decimal places, or whole numbers of at least 1. The value must be a finite `int` or `float` and not a `bool`, mirroring the existing CPU check, which rejects booleans.

Ray would accept `1.5`. We reject it, because it has no meaningful placement: the trial sees two device IDs and uses one. The 0.0001 floor and the precision rule match Ray's own check. Without them, values like `0.00001` would pass our validation and fail inside `tuner.fit()`, after the parent run exists.

`floor(1 / f)` trials share a GPU. That's simply Ray's bin packing, so the spec states it for clarity.

### D2: Feasibility gains a GPU dimension only when one is requested

`check_feasible` looks for one node with `CPU >= cpu`, `memory >= memory` and `GPU >= gpu` (treating a missing `GPU` as 0), and reports the maximum of each separately. The GPU clause appears in the error only when `gpu > 0`, so CPU-only messages stay byte-for-byte the same.

### D3: Each trial sets its own `CUDA_VISIBLE_DEVICES` from its assignment

For every trial, `run_trial` sets `CUDA_VISIBLE_DEVICES` to `",".join(ray.get_runtime_context().get_accelerator_ids()["GPU"])`, which is `""` when the trial has no GPU. It does this next to the thread variables, before the estimator is unpickled. That makes the "sees exactly its reserved GPUs" rule hold whatever the cluster sets:

- With Ray's default (zero-GPU tasks don't override), a 0-GPU trial would otherwise see every GPU.
- With `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1` on the cluster, GPU trials would otherwise all see every GPU and pile onto device 0.

Alternatives considered:
- Setting it only for 0-GPU trials: this breaks under the NOSET flag.
- Documenting `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1` as a cluster prerequisite: this is cluster configuration, which is outside our boundary.

Limitation: the variable only works if no library in the process has checked CUDA yet. Ray Tune runs each function-trainable trial in a fresh actor process, so this holds. A test asserts it on the GPU host (task 6.3). The rule covers CUDA only; LightGBM's OpenCL GPU path ignores the variable, which is another reason LightGBM GPU training is out of scope.

### D4: Device resolution is a params-only adapter method, separate from `prepare_trial`

There is a new adapter method, `StepAdapter.resolve_device(final, gpu: bool) -> dict[str, Any]`. It returns parameter settings, and the caller applies them with `set_params` on a clone. Because the settings are parameters, they survive every later `clone()`: per-fold clones in `_run_single_fit` and the step-wise path's own clone. A method that moved the module in place would be lost on the next clone.

`prepare_trial` keeps its thread job, now receives `{"cpu": int, "gpu": float}`, and is never called on the driver. That removes both the `KeyError` (a driver call with no `cpu` key) and leaking `n_jobs` into refits.

| Final estimator | `resolve_device(final, gpu=True)` | `resolve_device(final, gpu=False)` |
|---|---|---|
| XGBoost (built-in adapter) | `{"device": "cuda"}` if `device` is `None`, else `{}` | `{"device": "cpu"}` if `device` is a GPU value (driver fallback), else `{}` |
| LightGBM (built-in adapter) | `{}` | `{}` |
| Step protocol (protocol adapter) | `final.device_params(gpu=True)` if the estimator defines it, else `{}` | `final.device_params(gpu=False)` if defined, else `{}` |
| skorch recipe | Implements `device_params`: `{"device": "cuda"}` if `device` is `None`, else `{}` | `{"device": "cpu"}` if `device` is a CUDA device, else `{}` |
| scikeras recipe | No method: Keras picks the visible device, and D3 controls visibility | Not applicable |
| Incremental-fitting fallback, or no adapter | `{}` | `{}` |

The protocol method is named `device_params(self, gpu: bool) -> dict`. It must not change the estimator; it only returns settings. Exceptions propagate and fail the trial or refit. The method is optional, like `get_step_limit` and `get_step_patience`.

The device string is always `cuda`, never `cuda:<n>`. After D3, the trial's first visible device is CUDA's device 0. An explicit user ordinal such as `cuda:1` is used as given and refers to the trial's visible devices, which the docs will point out.

The skorch recipe's default `device` changes from `"cpu"` to `None`. skorch's own default is `"cpu"`, and an explicit `"cpu"` must take precedence, so the recipe needs a separate "unset" value, the same reasoning as `n_jobs=None`. With `None` and no resolution, the module and inputs stay on CPU. skorch's `__setstate__` turns a `None` device into `"cpu"`, and trials receive the net pickled, so the recipe overrides it to keep the device unset; otherwise every trial would see an explicit `"cpu"` and train on CPU. The visible change is `get_params()["device"]`, which is now `None`.

### D5: Adapters are resolved for every final estimator in GPU sessions

When `gpu > 0`, the search matches an adapter for the final estimator (bare, or the last step of any pipeline) through the existing registry order, whether the session trains step-wise or not. In single-fit sessions an unmatched estimator is not an error. It simply gets no resolution. The matched adapter is the only source of device settings. The single-fit `_resolve_trial_thread_settings` fallback stays a thread-only concern, so XGBoost resolution happens exactly once.

### D6: One table of GPU device settings serves validation and warnings

A small internal table lists, for each recognised library, the parameter names and the check for a GPU value:

- XGBoost `device`: matches `^(cuda|gpu)(:\d+)?$`.
- LightGBM `device_type` and `device`: `gpu` or `cuda`.
- skorch recipe `device`: a string starting with `cuda`, or a `torch.device` whose type is `cuda`.

With `gpu == 0`, the check before anything is recorded scans the configured estimator's deep parameters, every search-space value (Optuna categorical choices; fixed values), and the search's parameter defaults. It fails with an error naming the parameter. The driver's fallback check (D7) and the device snapshot (D9) use the same table.

### D7: Driver training resolves the device once per training run

The driver runs `_driver_device(search)` for every model it trains: the best-estimator refit at `fit`, the promotion refits, and the training-length probe at `promote()`.

- If the session reserves no GPU, the result is `None`: nothing is resolved and libraries use their defaults, exactly as before this change.
- Otherwise the result is `cuda` if the driver process sees a CUDA device, else `cpu`. Detection uses `torch.cuda.device_count()` if torch is importable. Otherwise it uses NVML through `ctypes` (`nvmlInit`, `nvmlDeviceGetCount_v2`), and treats a set `CUDA_VISIBLE_DEVICES` as limiting the count (empty means 0). If both fail, the result is `cpu`. XGBoost is the exception: it brings its own CUDA support, so for an XGBoost final NVML answers directly (when `xgboost.build_info()` reports a CUDA build), and a CPU-only torch in the same environment does not hide the GPU.

The clone gets `adapter.resolve_device(final, gpu=(result == "cuda"))`. When an explicit GPU setting is turned into `cpu`, a warning is emitted and recorded on the parent run.

### D8: After driver training, the model moves to CPU and the parameters are restored without side effects

To keep the best estimator's parameters equal to the config, driver training on a resolved device ends with a `finalize_device(fitted_final, configured_params)` step on the adapter:

- **XGBoost:** set the booster to CPU (`get_booster().set_param({"device": "cpu"})`), then restore the configured `device` with `setattr` on the estimator. This avoids `set_params`, which would push the value into the booster again.
- **Step protocol, including the skorch recipe:** move every torch module the estimator holds (`module_` and `criterion_` for skorch), and its optimizers' state, to CPU, then restore the configured values with `setattr`. The recipe moves inputs to the device its module is on, because after a CPU fallback the configured `device` still reads `cuda`. After this, `self.device` is `None`, inputs stay on CPU, and the module is on CPU, so `predict` works.

The spec deliberately leaves the weights' device unspecified. Moving to CPU is the simplest implementation that keeps `predict`, `score` and `promote` working and the parameters unchanged. A GPU driver pays a small prediction-speed cost, which is irrelevant at small-data scale.

Rejected alternative: keeping the effective device in the parameters. That breaks the "parameters equal config" rule the rest of the system relies on, including registry lineage and warm seeds.

### D9: The effective-device snapshot is per library, with values `cpu`, `cuda` or `unknown`

The trial's step and final reports gain a `devices` map next to the thread snapshot. Each entry is read from the fitted object, not from its configuration:

- **XGBoost:** (step reports read the in-training booster, which the adapter passes along with each step, because the estimator has none until `fit` ends) `json.loads(booster.save_config())["learner"]["generic_param"]["device"]`, which reflects the device after any fallback.
- **LightGBM:** `cpu` unless `device_type`/`device` (from `get_params()` or `_other_params`) is a GPU value and training succeeded.
- **skorch recipe:** `next(net.module_.parameters()).device.type`.
- **Keras (torch backend):** the device of the model's first variable.
- **Anything else:** omitted.

The snapshot function receives the fitted final estimator. The warning rule is: `gpu > 0`, at least one `cpu`, and no `cuda`. An empty map never warns. Pruned trials keep their last snapshot, and trials that fail before reporting record `unknown`.

### D10: Recording

- **Parent run:**
  - `resources_per_trial` canonical JSON now always includes `gpu`.
  - `refit_device` is `cuda`, `cpu` or `none` (nothing resolved: no GPU reservation, or no device resolution for the estimator; an explicit CPU setting records `cpu`), written when the best estimator is refit and omitted when `refit=False`.
  - `promotion_refit_device` is written at `promote()` the same way (`none` when no champion was refit).
  - The fallback warning, when one is emitted.
- **Child run:** the `devices` map and the device warning, following the naming of the existing thread-count parameters.

### D11: CUDA torch for the GPU test host through an opt-in, conflicting extra

A `torch-cuda` extra (`torch`, `skorch`) installs torch from an explicit PyTorch CUDA index, here `pytorch-cu132`, the only index that publishes torch 2.15. It is the result of this rule: choose the newest CUDA index that publishes the locked torch version with Turing (`sm_75`) in `torch.cuda.get_arch_list()`; the RTX 2060 Super is Turing.

- `[tool.uv] conflicts` declares `torch` and `torch-cuda` as mutually exclusive, and the torch source is gated per extra (`{ index = "pytorch-cpu", extra = "torch" }`, `{ index = "pytorch-cu132", extra = "torch-cuda" }`), so one lockfile pins both.
- The GPU host installs with `uv sync --extra torch-cuda --extra xgboost --extra keras`, then starts Ray from that environment.
- The `keras` extra uses whichever torch is installed.

This is test-host setup, not a user requirement. On a user's cluster, CUDA builds on the workers remain a cluster prerequisite.

Rejected alternative: installing CUDA torch outside the lockfile on the server. The GPU tests would then run against versions nothing pins.

### D12: Test layout

- **Plain `pytest` (no Ray):**
  - Validation and table checks.
  - `check_feasible` against mocked `ray.nodes()`.
  - `resolve_device` and `device_params` on clones.
  - Driver detection with a mocked torch/NVML.
  - `finalize_device` on a fitted XGBoost model.
- **`slow`** (run by `pytest -m "not k8s"`, i.e. CI): `ray.init(num_gpus=2)` scheduling tests (fake IDs are enough to check concurrency and D3's variable). Also search-level tests that check `best_params_`, MLflow records and `best_estimator_.get_params()`.
- **New `gpu` marker**, added to the default `addopts` exclusion (`not slow and not k8s and not gpu`) and accepted by the conftest guard that blocks `ray.init`:
  - Skip checks are per library: an XGBoost CUDA probe fit for XGBoost tests, and `torch.cuda.is_available()` for torch, skorch and Keras tests.
  - The "driver without a GPU" tests run the driver in a subprocess with `CUDA_VISIBLE_DEVICES=""`, connected to a Ray cluster already started on the host. A subprocess is needed because CUDA visibility is fixed per process once checked, and because a Ray head started by the driver would inherit the empty variable.
- **GitHub-hosted CI:** runs everything except `k8s` and `gpu`.

## Risks / Trade-offs

- **Trials that share a GPU can exhaust each other's VRAM.** Ray schedules fractions without enforcing memory. → Documented as a limitation; choosing a share is up to the user. The docs name the per-library behaviour: torch caches allocations, and JAX preallocates about 75% unless `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **GPU-trained trials and CPU refits can differ slightly.** XGBoost's GPU and CPU `hist` results aren't bit-identical. → `refit_device` is recorded, so a mismatch is visible. Remote GPU refits are a possible follow-up.
- **Worker images can lack CUDA builds.** → The trial runs on CPU and the D9 warning appears on every child run. The docs list the cluster prerequisites.
- **A worker process could have checked CUDA before D3 runs.** → Ray Tune runs function trainables in fresh actor processes. A `gpu` test asserts that two concurrent trials see different physical devices and that a 0-GPU trial sees none.
- **XGBoost's per-step scoring copies host data to a CUDA booster on every step** (`inplace_predict`). → Correct, and cheap enough at this template's data sizes; no follow-up. Spike (RTX 2060 Super, 4 threads, 20 features, 200 steps, median of 3), scoring cost per step:

  | Rows | CPU booster | CUDA booster |
  |---|---|---|
  | 500 | 0.8 ms | 1.2 ms |
  | 5,000 | 1.2 ms | 1.4 ms |
  | 50,000 | 5.3 ms | 3.3 ms |
- **Some recognised GPU settings are refused without a GPU reservation** (D6), turning some sessions that used to start into `fit` errors. → This is listed in the migration notes. Those sessions would now crash inside every trial anyway, because of D3.

## Migration Plan

This is additive, with three visible changes for users without `gpu`:

1. Trials on GPU nodes no longer see GPUs they didn't reserve, so torch or Keras estimators that silently used a node's GPU now train on CPU.
2. A recognised GPU device setting without a GPU reservation fails at `fit`.
3. The skorch recipe's `get_params()["device"]` is `None` instead of `"cpu"`. Training is the same.

The README's resources section and the recipe docstring call these out. Rollback is reverting the change. The new MLflow parameters are additive, and no stored format changes.
