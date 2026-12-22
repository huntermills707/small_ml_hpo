# Tasks

## 1. Test and environment scaffolding

- [x] 1.1 Register a `gpu` pytest marker in `pyproject.toml`, change the default `addopts` selection to `not slow and not k8s and not gpu`, and make the `tests/conftest.py` guard that blocks `ray.init` accept tests marked `gpu`. Add per-library skip helpers: an XGBoost CUDA probe fit, and `torch.cuda.is_available()`. Verify that plain `pytest` and `pytest -m gpu` both pass on a CPU-only machine, with the `gpu` tests skipped
- [x] 1.2 Add the `torch-cuda` extra (`torch`, `skorch`) with an explicit PyTorch CUDA index whose wheels for the locked torch include `sm_75`. Gate the torch source per extra, declare `torch`/`torch-cuda` in `[tool.uv] conflicts`, and update `uv.lock` (design D11). Verify that `uv lock` succeeds, that `uv sync --extra torch` still resolves `+cpu`, and that `uv sync --extra torch-cuda` resolves a CUDA build

## 2. GPU reservation and feasibility

- [x] 2.1 Accept `gpu` in `resources_per_trial` validation following design D1, replacing the dedicated GPU rejection. Update the "only 'cpu' and 'memory'" error text and the `_BaseSearch` docstring (`search.py:131-134`). Verify with plain-`pytest` tests covering every value in the "Invalid GPU count" scenario plus 0, 0.5, 1 and 2, that `get_params()` keeps the value as given, and that the existing `({"gpu": 1}, "only CPU and memory")` case in `tests/test_search.py` is replaced
- [x] 2.2 Include `gpu` (default 0) in the resolved resources and forward it through `tuning.py` to `tune.with_resources`. Verify with `slow` tests on `ray.init(num_gpus=2)` that `{"cpu": 4, "gpu": 1}` with `max_concurrent_trials=4` never runs more than 2 trials at once, and that `gpu: 0.4` on a 1-GPU instance runs 2 at once
- [x] 2.3 Extend `cluster.check_feasible` with the GPU dimension (design D2). Verify with mocked-`ray.nodes()` tests for the "GPU requested on a cluster without GPUs" and "GPUs and CPUs on different nodes" scenarios, and that the CPU-only error message is byte-for-byte unchanged
- [x] 2.4 Record `gpu` in the parent run's `resources_per_trial` (always, including 0). Verify with a `slow` test that `gpu: 0.5` records 0.5 and a CPU-only session records 0
- [x] 2.5 Document `gpu`, fractional sharing as a VRAM limitation the user judges (torch caching, JAX preallocation), and the cluster prerequisites in the README's resources section, without displacing the section's first `{"cpu": 1}` example that `tests/test_readme.py` checks. Verify that `tests/test_readme.py` passes and the new GPU example parses as a valid configuration

## 3. Device resolution

- [x] 3.1 Add the table of GPU device settings (design D6) and the check, before anything is recorded, that rejects recognised GPU settings without a GPU reservation, covering the configured estimator, search-space values and parameter defaults. Verify with plain-`pytest` tests for XGBoost `cuda`/`cuda:1`/`gpu`/`gpu:0`, LightGBM `device_type="cuda"` in a pipeline, a search space containing `"cuda"`, and that no experiment is created
- [x] 3.2 Add `StepAdapter.resolve_device(final, gpu) -> dict` (default `{}`), implement it for the XGBoost adapter per the design D4 table, keep LightGBM at `{}`, and pass `{"cpu", "gpu"}` to `prepare_trial`. Update the `stepwise.py` docstrings ("GPU stays out of scope"). Verify with plain-`pytest` tests on clones for every XGBoost row of the D4 table, and that the existing adapter tests pass
- [x] 3.3 Add the optional protocol method `device_params(gpu) -> dict`, call it from the protocol adapter's `resolve_device`, and implement it in `recipes/skorch_step.py`, changing the default `device` to `None` with a docstring note. Verify with a toy protocol estimator that the method is consulted only through `resolve_device`, that an estimator without it gets `{}`, and that the recipe's conformance check and epoch-equivalence tests still pass on CPU
- [x] 3.4 Spike: measure step-wise XGBoost per-step scoring against a CUDA booster (host data copied by `inplace_predict` each step) on the GPU host, compared with CPU. Record the outcome and any follow-up in design.md (Risks)
- [x] 3.5 Match a step adapter for every final estimator (bare, or the last step of any pipeline) in sessions with `gpu > 0`, step-wise or not, with no error when none matches in single-fit sessions (design D5). Verify with plain-`pytest` tests that a bare XGBoost estimator and a plain `Pipeline` ending in the skorch recipe resolve their adapters, and that an unmatched estimator in a `CVSearch` resolves to none without error

## 4. Trial device environment and recording

- [x] 4.1 In `run_trial`, set `CUDA_VISIBLE_DEVICES` from the trial's assigned GPU IDs (empty when none) before unpickling the estimator (design D3). Verify with a `slow` test on `ray.init(num_gpus=2)` that 0-GPU trials see `""`, and that two concurrent 1-GPU trials see two different IDs even when `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1` is set for the instance
- [x] 4.2 Apply `adapter.resolve_device(final, gpu=True)` to the trial clone in trials with `gpu > 0`, before training, in both the step-wise and the single-fit paths. Verify with `slow` fake-GPU tests that XGBoost trial clones carry `device="cuda"` (in every fold of a `CVSearch` too), that an explicit `"cpu"` is kept, and, at search level, that `best_params_`, the MLflow config and `best_estimator_.get_params()` keep `device` unset
- [x] 4.3 Add the per-library `devices` snapshot (design D9), reading from the fitted final estimator, to step and final reports. Log it per child run, keep the last snapshot for pruned trials, and record `unknown` for trials that fail before reporting. Verify with `slow` tests: a CPU XGBoost trial records `cpu`, a pruned step-wise trial keeps its last snapshot, and a trial that fails early records `unknown`
- [x] 4.4 Record the "reserved GPU but trained on CPU" warning following design D9's rule. Verify with a `slow` fake-GPU LightGBM session that every child run carries the warning, that an estimator with no determinable device gets none, and that `gpu == 0` sessions have none

## 5. Driver training device

- [x] 5.1 Implement driver GPU detection (design D7: torch if importable, else NVML respecting `CUDA_VISIBLE_DEVICES`, else `cpu`), used only when the session reserves GPUs. Verify with plain-`pytest` tests that mock torch and NVML for each branch, including `CUDA_VISIBLE_DEVICES=""`
- [x] 5.2 Resolve the device for the best-estimator refit and apply `finalize_device` afterwards (design D8): an XGBoost booster goes to CPU through `set_param`, the skorch module and criterion go to CPU, and configured params are restored with `setattr`. Verify with plain-`pytest` tests on a fitted XGBoost model that the booster config reads `cpu`, the sklearn `device` reads its configured value, and `predict` plus a pickle round-trip work
- [x] 5.3 Apply the same driver device to promotion refits and to `_champion_training_length`'s probe. Verify with `slow` tests using mocked detection, for a champion config not tried in the session, that the probe and the refit both receive the resolved settings
- [x] 5.4 Emit and record the fallback warning when an explicit GPU setting becomes `cpu` on the driver, and record `refit_device` and `promotion_refit_device` (`cuda`/`cpu`/`none`; omitted when `refit=False`) (design D10). Verify with `slow` tests for the "Explicit CUDA device on a driver without a GPU", "No device resolved" and "No refit" scenarios
- [x] 5.5 Document driver training (GPU when the driver has one, possible small GPU/CPU differences, weights' device unspecified, convert artifacts for deployment) in the README. Verify that the section names `refit_device` and `promotion_refit_device` and that `tests/test_readme.py` passes

## 6. Real-GPU verification

- [x] 6.1 Set up the GPU host: `uv sync --extra torch-cuda --extra xgboost --extra keras`, then `ray start --head` from that environment. Verify that `torch.cuda.get_arch_list()` includes `sm_75` and that `ray.cluster_resources()["GPU"] == 2`
- [x] 6.2 Add `gpu`-marked tests: XGBoost trials train on the GPU (child runs record `cuda`); the skorch recipe trains on the GPU in a holdout search with pruning and as a bare estimator in a `CVSearch`; a Keras recipe (torch backend) trains on the GPU. Verify by running `pytest -m gpu` on the GPU host
- [x] 6.3 Add `gpu`-marked visibility tests on real hardware: two concurrent 1-GPU trials use different physical GPUs (by PCI bus ID), and a 0-GPU trial on the GPU host sees no CUDA device in torch. Verify by running `pytest -m gpu` on the GPU host
- [x] 6.4 Add `gpu`-marked driver tests: from a driver that sees a GPU, `predict`, `score` and `promote` succeed after GPU refits of the skorch recipe and of XGBoost, with params unchanged. From a subprocess driver with `CUDA_VISIBLE_DEVICES=""` connected to the running cluster, the refits and the length probe train on CPU and `refit_device` records `cpu`. Verify by running `pytest -m gpu` on the GPU host and pasting the passing output into the PR description
- [x] 6.5 Run plain `pytest` and `pytest -m "not k8s"` on a CPU-only machine. Verify that both pass, with searches without `gpu` showing only the migration changes listed in design.md

## 7. GPU trials on Kubernetes

- [x] 7.1 Add `deploy/kind/up.sh --gpu`: GPUs passed to the kind node, the NVIDIA runtime and device plugin in the cluster, CUDA extras in the project image. Verify on the GPU host that the node advertises `nvidia.com/gpu: 2`
- [x] 7.2 Add a `k8s` test running XGBoost and skorch trials on whole GPUs and XGBoost trials on half GPUs, on two GPU workers and a head without a GPU. Verify that every child run records `cuda`, that both workers were used and that `refit_device` is `cpu`
- [x] 7.3 Add `deploy/kind/test-remote.sh`. Verify that one run passes the `gpu` and `k8s` suites on the GPU host and removes the cluster

## Workflow follow-up

- Archive the change after the `gpu` and `k8s` suites have passed on the GPU host.
