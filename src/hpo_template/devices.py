"""GPU device settings, driver GPU detection and effective-device snapshots.

Placement follows the rule the thread settings already follow: it is
resolved on clones, explicit settings win, and neither the recorded config
nor the best estimator's parameters change.

- ``gpu_settings`` recognises the estimator parameters that ask for a GPU
  (design D6); without a GPU reservation they are rejected at ``fit``.
- ``train_on_driver`` wraps every model the driver trains in a session that
  reserves GPUs (designs D7/D8): a GPU when the driver sees one, else CPU.
- ``device_snapshot`` reads where a fitted estimator actually trained
  (design D9), from the fitted object rather than its configuration.

Libraries are looked up in ``sys.modules``: an instance of a library's class
can only exist once the library is imported, so nothing is imported here
just to perform a check.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable

from sklearn.pipeline import Pipeline

CPU = "cpu"
CUDA = "cuda"
UNKNOWN = "unknown"
NONE = "none"

_GPU_DEVICE = re.compile(r"(cuda|gpu)(:\d+)?")


def final_estimator(est: Any) -> Any:
    """A pipeline's final step, through nested pipelines, or the bare
    estimator itself."""
    while isinstance(est, Pipeline):
        est = est.steps[-1][1]
    return est


def _isinstance_of(obj: Any, module: str, cls: str) -> bool:
    loaded = sys.modules.get(module)
    kind = getattr(loaded, cls, None) if loaded is not None else None
    return isinstance(kind, type) and isinstance(obj, kind)


def _library(est: Any) -> str | None:
    if _isinstance_of(est, "xgboost", "XGBModel"):
        return "xgboost"
    if _isinstance_of(est, "lightgbm", "LGBMModel"):
        return "lightgbm"
    # The recipe is copied into user projects, so it is recognised by what
    # it is (a skorch net with the step protocol), not by its class.
    if _isinstance_of(est, "skorch", "NeuralNet") and callable(
        getattr(est, "fit_step", None)
    ):
        return "skorch"
    if _isinstance_of(est, "scikeras.wrappers", "BaseWrapper"):
        return "keras"
    return None


# --- recognised GPU device settings (design D6) ------------------------------------

# library -> the parameter names that select its device
_DEVICE_PARAMS = {
    "xgboost": ("device",),
    "lightgbm": ("device_type", "device"),
    "skorch": ("device",),
}


def is_gpu_value(value: Any) -> bool:
    """True for ``cuda``/``gpu`` (with or without an ordinal) and for a
    ``torch.device`` of type ``cuda``."""
    if isinstance(value, str):
        return _GPU_DEVICE.fullmatch(value) is not None
    return getattr(value, "type", None) == CUDA


def _owner(est: Any, name: str) -> Any:
    """The (sub-)estimator that owns the deep parameter ``name``."""
    for part in name.split("__")[:-1]:
        if not hasattr(est, "get_params"):
            return None
        est = est.get_params(deep=True).get(part)
    return est


def _is_device_param(est: Any, name: str) -> bool:
    bare = name.rsplit("__", 1)[-1]
    if not any(bare in names for names in _DEVICE_PARAMS.values()):
        return False
    return bare in _DEVICE_PARAMS.get(_library(_owner(est, name)) or "", ())


def gpu_settings(est: Any) -> dict[str, Any]:
    """The recognised GPU device settings on ``est``, by deep parameter
    name: pipeline steps and nested estimators included."""
    return {
        name: value for name, value in est.get_params(deep=True).items()
        if is_gpu_value(value) and _is_device_param(est, name)
    }


def reject_gpu_settings(est: Any, distributions: dict[str, Any],
                        defaults: dict[str, Any] | None) -> None:
    """Fail when a session that reserves no GPU asks a library for one."""
    found = [(name, value, "on the estimator")
             for name, value in gpu_settings(est).items()]
    for name, dist in distributions.items():
        found += [(name, value, "in the search space")
                  for value in getattr(dist, "choices", ())
                  if is_gpu_value(value) and _is_device_param(est, name)]
    found += [(name, value, "in param_defaults")
              for name, value in (defaults or {}).items()
              if is_gpu_value(value) and _is_device_param(est, name)]
    if found:
        name, value, where = found[0]
        raise ValueError(
            f"parameter '{name}' is set to {value!r} {where}, but the search "
            "reserves no GPU, so its trials see none; reserve one with "
            "\"gpu\" in resources_per_trial, such as "
            "resources_per_trial={\"cpu\": 1, \"gpu\": 1}, or remove the "
            "setting"
        )


# --- training on the driver (designs D7, D8) ----------------------------------------


def _nvml_device_count() -> int:
    """GPUs NVML reports, limited by ``CUDA_VISIBLE_DEVICES`` when set."""
    import ctypes

    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    if nvml.nvmlInit_v2() != 0:
        return 0
    try:
        count = ctypes.c_uint(0)
        if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return 0
    finally:
        nvml.nvmlShutdown()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return count.value
    visible = 0
    for entry in (e.strip() for e in mask.split(",")):
        # CUDA ignores the first invalid entry and everything after it
        if entry.isdigit():
            if int(entry) >= count.value:
                break
        elif not entry.startswith(("GPU-", "MIG-")):
            break
        visible += 1
    return visible


def driver_device(library: str | None = None) -> str:
    """``cuda`` when this process sees a CUDA device that ``library`` can
    use, else ``cpu``.

    XGBoost brings its own CUDA support, so NVML answers for it: an
    installed CPU-only torch says nothing about it. For everything else
    torch answers when it is installed, since a torch-backed estimator can
    only use what torch itself sees.
    """
    try:
        if library == "xgboost":
            import xgboost

            if not xgboost.build_info().get("USE_CUDA"):
                return CPU
            count = _nvml_device_count()
        else:
            try:
                import torch
            except Exception:  # not installed, or its libraries do not load
                count = _nvml_device_count()
            else:
                count = torch.cuda.device_count()
    except Exception:
        count = 0  # no NVIDIA driver on this machine
    return CUDA if count > 0 else CPU


def _placed_on(settings: dict[str, Any], configured: Any) -> str:
    """The device to record when the driver has a GPU: what the resolved
    settings chose, else the estimator's own ``device``. An explicit CPU
    setting wins over the driver's GPU, and an estimator that says nothing
    had no device resolved."""
    values = list(settings.values()) or [configured]
    if any(is_gpu_value(v) for v in values):
        return CUDA
    # "cpu", "cpu:0" or a torch.device
    if any(str(v).split(":")[0] == CPU for v in values):
        return CPU
    return CUDA if settings else NONE


@dataclass
class DriverTraining:
    """What :func:`train_on_driver` did: ``device`` is ``cuda``, ``cpu`` or
    ``none`` (nothing was resolved)."""

    result: Any
    device: str = NONE
    warning: str | None = None


def train_on_driver(est: Any, adapter: Any, train: Callable[[], Any],
                    what: str) -> DriverTraining:
    """Run ``train`` (which trains ``est``) on the driver's resolved device.

    ``adapter`` is the session's step adapter when it reserves GPUs, else
    None: then, and for adapters that do not resolve devices, the estimator
    trains exactly as configured. Afterwards the estimator's parameters read
    as configured again, whatever device it trained on.
    """
    final = final_estimator(est)
    if adapter is None or not adapter.resolves_device(final):
        return DriverTraining(train())
    device = driver_device(_library(final))
    settings = adapter.resolve_device(final, device == CUDA)
    params = final.get_params(deep=True)
    configured = {name: params.get(name) for name in settings}
    if settings:
        final.set_params(**settings)
    warning = None
    if device == CPU:
        replaced = {n: v for n, v in configured.items() if is_gpu_value(v)}
        if replaced:
            described = ", ".join(f"{n}={v!r}" for n, v in replaced.items())
            warning = (
                f"the driver sees no GPU: the {what} trains on CPU instead "
                f"of the configured {described}"
            )
    else:
        device = _placed_on(settings, params.get("device"))
    result = train()
    if settings:
        # fit_with_length may have replaced the final step with a clone
        adapter.finalize_device(final_estimator(est), configured)
    return DriverTraining(result, device, warning)


def restore_params(final: Any, configured: dict[str, Any]) -> None:
    """Put configured values back on a fitted estimator without side effects:
    ``set_params`` would push them into the fitted model."""
    for name, value in configured.items():
        if "__" in name:
            final.set_params(**{name: value})
        else:
            setattr(final, name, value)


def move_torch_state_to_cpu(final: Any) -> None:
    """Move an estimator's torch modules, and its optimizers' state, to CPU."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    for value in list(vars(final).values()):
        if isinstance(value, torch.nn.Module):
            value.to(CPU)
        elif isinstance(value, torch.optim.Optimizer):
            for state in value.state.values():
                for key, item in state.items():
                    if isinstance(item, torch.Tensor):
                        state[key] = item.to(CPU)


# --- effective devices (design D9) ---------------------------------------------------


def _known(device: str) -> str:
    return device if device in (CPU, CUDA) else UNKNOWN


def _xgboost_device(final: Any, model: Any) -> str:
    booster = model if model is not None else final.get_booster()
    config = json.loads(booster.save_config())
    device = config["learner"]["generic_param"]["device"]
    return _known(device.split(":")[0])


def _lightgbm_device(final: Any, model: Any) -> str:
    # LightGBM fails rather than falling back when it cannot use a GPU, so
    # after a successful fit the setting is where it trained.
    return CUDA if gpu_settings(final) else CPU


def _skorch_device(final: Any, model: Any) -> str:
    return _known(next(final.module_.parameters()).device.type)


def _keras_device(final: Any, model: Any) -> str | None:
    import keras

    if keras.backend.backend() != "torch":
        return None
    return _known(final.model_.variables[0].value.device.type)


_SNAPSHOTS = {
    "xgboost": _xgboost_device,
    "lightgbm": _lightgbm_device,
    "skorch": _skorch_device,
    "keras": _keras_device,
}


def device_snapshot(est: Any, model: Any = None) -> dict[str, str]:
    """Where a trained estimator's final step trained, by library.

    ``model`` is the in-training native model, for libraries whose estimator
    exposes it only once training ends. Libraries whose device cannot be
    determined are left out; a failing read is recorded as unknown.
    """
    final = final_estimator(est)
    library = _library(final)
    if library is None:
        return {}
    try:
        device = _SNAPSHOTS[library](final, model)
    except Exception:
        device = UNKNOWN  # a snapshot is advisory; it must never break a report
    return {} if device is None else {library: device}
