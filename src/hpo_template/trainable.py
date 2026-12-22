"""Trial function: clone + set_params, single-fit CV or stepwise single-split.

Design D3: a trial clones the session's estimator, applies its config, and
either

- fits once per fold and reports the mean validation score (single-fit
  trials, the default), or
- trains step by step on the session's single validation split, reporting
  from ``on_step`` with ``steps``/``best_step`` keys (stepwise trials, when
  pruning is enabled).

Ray 2.60 specifics (learned the hard way): ``ray.train.report`` raises inside
function trainables, so we use ``tune.report``; and ASHA stops a trial by
raising ``SystemExit(0)`` *inside* ``tune.report()`` when the trial reaches
``max_t`` — by which point the AIR session is already torn down, so post-hoc
reports from the trainable are no-ops and the driver classifies outcomes from
the recorded stream (see tuning.TrialRecord).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import ray
from ray import tune
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from hpo_template.devices import device_snapshot, final_estimator


def _take(data: Any, idx: Any) -> Any:
    if data is None:
        return None
    if hasattr(data, "iloc"):
        return data.iloc[idx]
    return np.asarray(data)[idx]


def _thread_snapshot() -> dict[str, int]:
    """Effective thread counts of every library loaded in the trial
    (design D7): one entry per native pool (keyed by its internal API
    name), plus torch when it is imported. Taken immediately before a
    report, so step reports carry post-training counts."""
    import sys

    import threadpoolctl

    snapshot: dict[str, int] = {}
    try:
        for pool in threadpoolctl.threadpool_info():
            name = str(pool.get("internal_api") or pool.get("api") or "unknown")
            threads = int(pool["num_threads"])
            snapshot[name] = max(snapshot.get(name, 0), threads)
    except Exception:
        pass  # a snapshot is advisory; it must never break a report
    if "torch" in sys.modules:
        try:
            snapshot["torch"] = int(sys.modules["torch"].get_num_threads())
        except Exception:
            pass  # a snapshot is advisory; it must never break a report
    return snapshot


def _report(payload: dict[str, Any]) -> None:
    """tune.report with the effective-thread snapshot attached."""
    payload = dict(payload)
    payload["threads"] = _thread_snapshot()
    tune.report(payload)


def _report_failure(error_score: Any, extra: dict[str, Any] | None = None) -> None:
    report = {"score": error_score, "outcome": "failed"}
    report.update(extra or {})
    _report(report)


def _is_lightgbm_estimator(obj: Any) -> bool:
    """True for LightGBM scikit-learn estimators (including user subclasses).

    ``isinstance`` against ``lightgbm.LGBMModel`` is the primary check;
    ``_process_n_jobs`` (LightGBM's own None/-k resolution hook) is a
    fallback for wrappers that duck-type it. LightGBM is optional, so a
    missing package simply means no LightGBM estimator is present.
    """
    try:
        from lightgbm import LGBMModel
    except ImportError:
        LGBMModel = None
    if LGBMModel is not None and isinstance(obj, LGBMModel):
        return True
    return hasattr(obj, "_process_n_jobs")


def _is_xgboost_estimator(obj: Any) -> bool:
    """True for XGBoost scikit-learn estimators (including user subclasses).

    ``isinstance`` against ``xgboost.XGBModel`` is the check; XGBoost is
    optional, so a missing package simply means no XGBoost estimator is
    present.
    """
    try:
        from xgboost import XGBModel
    except ImportError:
        XGBModel = None
    return XGBModel is not None and isinstance(obj, XGBModel)


def _resolve_trial_thread_settings(est: Any, trial_cpus: int) -> None:
    """Resolve LightGBM's and XGBoost's unset ``n_jobs`` to the trial's CPU
    reservation.

    LightGBM's scikit-learn API resolves ``n_jobs=None`` to the machine's
    physical cores and passes that as an explicit ``num_threads`` on every
    fit, overriding both ``OMP_NUM_THREADS`` and ``threadpool_limits`` —
    a trial that left ``n_jobs`` unset would use the whole node. XGBoost's
    scikit-learn API does the same with an explicit ``nthread``. Resolve
    the unset value on the trial's clone only: explicit settings always
    win, non-library ``n_jobs`` parameters (joblib semantics, where
    ``None`` already means one worker) are left alone, and neither the
    recorded config nor the driver refits change. Step-adapter ``n_jobs``
    resolution (for pipeline finals) lives in each adapter's
    ``prepare_trial``; this fallback covers estimators that never shipped
    an adapter, such as single-fit XGBoost sessions.
    """
    overrides = {}
    for name, value in est.get_params(deep=True).items():
        if value is not None or name.rsplit("__", 1)[-1] != "n_jobs":
            continue
        owner = est
        for part in name.split("__")[:-1]:
            # deep=True exposes sub-estimators under their step names
            owner = owner.get_params(deep=True).get(part)
            if owner is None:
                break
        if owner is not None and (_is_lightgbm_estimator(owner)
                                  or _is_xgboost_estimator(owner)):
            overrides[name] = trial_cpus
    if overrides:
        est.set_params(**overrides)


def run_trial(
    config: dict[str, Any],
    *,
    estimator: Any = None,
    X: Any = None,
    y: Any = None,
    folds: list | None = None,
    scorer: Any = None,
    max_iter: int | None = None,
    stepwise: bool = False,
    step_adapter: Any = None,
    return_train_score: bool = False,
    error_score: Any = np.nan,
    trial_cpus: int = 1,
    trial_gpus: float = 0,
) -> None:
    """Ray Tune trainable for one trial (design D3).

    Every reported result carries the trial's Ray node ID (design D7); the
    fits run with native thread pools limited to the trial's CPU reservation
    (design D6), without touching the searched config. The estimator and
    the step adapter arrive as cloudpickled bytes (design D7) and are
    unpickled here, after the standard thread-count environment variables
    are set to the trial's reservation — so libraries that size their
    thread pools at import (torch reads ``OMP_NUM_THREADS``) come up
    inside the reservation. ``step_adapter`` is the adapter the driver
    resolved at ``fit``; trials never consult a worker-side registry.

    ``CUDA_VISIBLE_DEVICES`` is set at the same point to exactly the GPUs
    Ray assigned to this trial (empty when it reserved none): Ray leaves it
    alone for zero-GPU tasks, and a cluster can stop Ray setting it at all.
    """
    import os

    import cloudpickle

    node_id = ray.get_runtime_context().get_node_id()
    if estimator is None or X is None or folds is None or scorer is None:
        raise RuntimeError(
            "trainable requires estimator, X, folds and scorer "
            "(use tune.with_parameters)"
        )
    if stepwise and max_iter is None:
        raise RuntimeError(
            "a stepwise trial requires a step budget (max_iter); None means "
            "no budget and is only valid for single-fit trials"
        )
    # Before the estimator and scorer (and thus any heavy library they
    # import) are loaded: size the standard native pools to the reservation.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(trial_cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
        ray.get_runtime_context().get_accelerator_ids()["GPU"]
    )
    est = cloudpickle.loads(estimator)
    scorer = cloudpickle.loads(scorer)
    step_adapter = (cloudpickle.loads(step_adapter)
                    if step_adapter is not None else None)
    est = clone(est).set_params(**config)
    _resolve_trial_thread_settings(est, trial_cpus)
    if step_adapter is not None:
        final = final_estimator(est)
        step_adapter.prepare_trial(final, {"cpu": trial_cpus,
                                           "gpu": trial_gpus})
        if trial_gpus > 0:
            # Parameters, not placement: they survive the clones made below
            # (one per fold, or the step-wise path's fresh final).
            settings = step_adapter.resolve_device(final, True)
            if settings:
                final.set_params(**settings)
    with threadpool_limits(limits=trial_cpus):
        if stepwise:
            _run_stepwise(est, X, y, folds[0], scorer, max_iter, error_score,
                          node_id, step_adapter)
        else:
            _run_single_fit(est, X, y, folds, scorer, return_train_score,
                            error_score, node_id)


def _run_single_fit(est: Any, X: Any, y: Any, folds: list, scorer: Any,
                    return_train_score: bool, error_score: Any,
                    node_id: str) -> None:
    split_scores: list[float] = []
    split_train: list[float] = []
    try:
        for train_idx, val_idx in folds:
            fold_est = clone(est)
            fold_est.fit(_take(X, train_idx), _take(y, train_idx))
            split_scores.append(
                float(scorer(fold_est, _take(X, val_idx), _take(y, val_idx)))
            )
            if return_train_score:
                split_train.append(
                    float(scorer(fold_est, _take(X, train_idx),
                                 _take(y, train_idx)))
                )
    except Exception:
        if error_score == "raise":
            raise
        _report_failure(error_score, {"node_id": node_id})
        return
    mean_score = float(np.mean(split_scores))
    report: dict[str, Any] = {
        "score": mean_score,
        "split_scores": split_scores,
        "outcome": "failed" if np.isnan(mean_score) else "completed",
        "node_id": node_id,
        "devices": device_snapshot(fold_est),
    }
    if return_train_score:
        report["mean_train_score"] = float(np.mean(split_train))
        report["split_train_scores"] = split_train
    _report(report)


def _run_stepwise(est: Any, X: Any, y: Any, fold: Any, scorer: Any,
                  max_iter: int, error_score: Any, node_id: str,
                  step_adapter: Any = None) -> None:
    train_idx, val_idx = fold
    state: dict[str, Any] = {
        "steps": 0,
        "best_step": 0,
        "best_score": float("-inf"),
        "model": None,  # the library's in-training model, where it has one
    }

    def on_model(model: Any) -> None:
        state["model"] = model

    def on_step(step: int, score: float, best_step: int) -> None:
        if score > state["best_score"]:
            state["best_score"] = score
        state["steps"] = step
        state["best_step"] = best_step
        # Best-so-far on the final step: ASHA stops a full-length trial by
        # raising SystemExit inside this very report, and that last record is
        # what the driver keeps as the trial's final score.
        report_score = state["best_score"] if step >= max_iter else score
        _report({"score": report_score, "steps": step,
                 "best_step": best_step, "node_id": node_id,
                 "devices": device_snapshot(est, state["model"])})

    try:
        result = est.fit_steps(
            _take(X, train_idx), _take(y, train_idx),
            _take(X, val_idx), _take(y, val_idx),
            scorer=scorer, max_steps=max_iter, on_step=on_step,
            adapter=step_adapter, on_model=on_model,
        )
    except SystemExit:
        # ASHA stopped this trial inside tune.report; the session is already
        # torn down, so this follow-up report is best-effort. The driver
        # classifies the outcome from the recorded steps: a trial stopped at
        # the full budget completed; earlier means pruned. A trial that
        # never produced a usable score is failed, whatever its length.
        steps = state["steps"]
        if state["best_step"] == 0:
            outcome = "failed"
            score = error_score
        else:
            outcome = "completed" if steps >= max_iter else "pruned"
            score = state["best_score"]
        try:
            _report({
                "score": score,
                "steps": steps,
                "best_step": state["best_step"],
                "outcome": outcome,
                "node_id": node_id,
            })
        except SystemExit:
            pass
        return
    except Exception:
        if error_score == "raise":
            raise
        _report_failure(error_score, {"steps": state["steps"],
                                      "best_step": state["best_step"],
                                      "node_id": node_id})
        return
    if result.best_step == 0:
        # Every validation score was NaN: no usable result, so the trial is
        # failed rather than completed with sentinel values.
        _report({
            "score": error_score,
            "steps": result.steps,
            "best_step": 0,
            "outcome": "failed",
            "node_id": node_id,
            "devices": device_snapshot(est, state["model"]),
        })
        return
    _report({
        "score": result.best_score,
        "steps": result.steps,
        "best_step": result.best_step,
        "outcome": "completed",
        "node_id": node_id,
        "devices": device_snapshot(est, state["model"]),
    })
