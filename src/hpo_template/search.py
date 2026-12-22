"""HoldoutSearch and CVSearch: the scikit-learn-style search estimators.

The public flow reads like scikit-learn: construct with an estimator and
Optuna distributions, ``fit(X, y)`` to run one session (seed selection, Ray
Tune + Optuna, MLflow parent/child runs, trials table, refit of the best
config), then ``score``/``promote`` on held-out data and inspect the fitted
attributes. The two classes differ only in how trials are validated:
``HoldoutSearch`` scores every trial on one train/validation split, with
ASHA pruning on by default; ``CVSearch`` scores the mean over the folds of
``cv``, without pruning. Everything else — sessions and modes, parents and
seeds, tracking, scoring, refit, promotion — lives once in ``_BaseSearch``.

``__init__`` only stores arguments (scikit-learn convention), so
``get_params``/``set_params``/``clone`` work; all validation happens in
``fit``, before anything is recorded.
"""

from __future__ import annotations

import itertools
import json
import math
import numbers
import os
import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv
from sklearn.utils import check_random_state
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from hpo_template import cluster, devices, promotion, storage, tracking
from hpo_template import tuning as tuning_mod
from hpo_template.data import data_digest, feature_schema, log_dataset_input
from hpo_template.seeds import Candidate, select_seeds
from hpo_template.space import (
    MODES,
    POLICIES,
    check_compatibility,
    fingerprint,
    serialize_distributions,
    validate_distributions,
)
from hpo_template.stepwise import resolve_step_adapter

DEFAULT_TRACKING_URI = "sqlite:///./mlruns/mlflow.db"


def _resolve_tracking_uri(tracking_uri: str | None) -> str:
    if tracking_uri:
        return tracking_uri
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


_SEED_BOUND = 2**31 - 1


def _derive_seeds(random_state: Any) -> tuple[int, int]:
    """Resolve ``random_state`` into ``(sampler_seed, refit_seed)``.

    Follows the scikit-learn convention (``check_random_state``):

    - an integer (Python or NumPy) is used directly as the Optuna sampler
      seed, and the refit seed (design D1) is derived from it, so a seeded
      session is fully reproducible;
    - a ``RandomState`` instance is drawn from (and so advanced), as with
      any scikit-learn estimator;
    - ``None`` draws from NumPy's global random state, so unseeded sessions
      differ from one another unless ``np.random.seed`` was set.

    The refit seed is recorded on the parent run either way.
    """
    if isinstance(random_state, numbers.Integral):
        seed = int(random_state)
        refit_seed = int(np.random.RandomState(seed).randint(0, _SEED_BOUND))
        return seed, refit_seed
    rng = check_random_state(random_state)
    refit_seed = int(rng.randint(0, _SEED_BOUND))
    sampler_seed = int(rng.randint(0, _SEED_BOUND))
    return sampler_seed, refit_seed


def _is_gpu_count(amount: Any) -> bool:
    """0, a fraction Ray can schedule, or a whole number of GPUs.

    Stricter than Ray, which accepts 1.5 (a model trains on one GPU) and
    rejects fractions finer than 0.0001 only once tuning has started.
    """
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return False
    if isinstance(amount, float) and not math.isfinite(amount):
        return False
    if 0 < amount < 1:
        return amount >= 0.0001 and round(amount, 4) == amount
    return amount >= 0 and amount == int(amount)


def _best_estimator_has(attr: str) -> Any:
    def check(search: "_BaseSearch") -> bool:
        search._check_refit()
        return hasattr(search.best_estimator_, attr)

    return check


# Shared constructor defaults, as module constants so both search classes
# use the identical objects (get_params/clone parity, NaN included).
DEFAULT_N_TRIALS = 10
DEFAULT_ERROR_SCORE = np.nan
DEFAULT_MODE = "fresh"
DEFAULT_PARENTS: tuple = ()
DEFAULT_N_SEEDS = 1
DEFAULT_N_STARTUP_TRIALS = 0
DEFAULT_GAMMA = 0.8
DEFAULT_POLICY = "defaults"
DEFAULT_EXPERIMENT_NAME = "hpo_template"
DEFAULT_PROMOTION_MARGIN = 0.0
DEFAULT_MAX_CONCURRENT_TRIALS = 4
# HoldoutSearch-only defaults.
DEFAULT_VALIDATION = 0.2
DEFAULT_MAX_ITER = 1000


class _BaseSearch(MetaEstimatorMixin, BaseEstimator):
    """The shared session pipeline of the two search estimators.

    Not instantiable on its own: :class:`HoldoutSearch` and
    :class:`CVSearch` declare the full constructor signatures and the
    protocol hooks (``_validate_protocol``, ``_resolve_folds``,
    ``_pruning``); everything else lives here.

    Storage parameters (URIs, validated when ``fit`` is called):

    - ``artifact_location``: where MLflow stores the session's artifacts
      (the trials table, and the models logged by ``promote``). ``None``
      uses the tracking store's default location.
    - ``storage_path``: where Ray Tune writes per-trial results. ``None``
      uses Ray's default (``RAY_STORAGE``, else ``~/ray_results``).

    Concurrency and cluster parameters (validated when ``fit`` is called):

    - ``max_concurrent_trials``: how many trials run at once (default 4).
    - ``resources_per_trial``: what each trial reserves while it runs, as
      ``{"cpu": m, "memory": k, "gpu": g}`` — ``cpu`` a whole number ≥ 1,
      ``memory`` bytes or a size string such as ``"4GB"``/``"4GiB"``, ``gpu``
      0, a fraction below 1 (trials share a GPU, without memory isolation)
      or a whole number. ``None`` reserves 1 CPU; GPUs are opt-in, and a
      trial that reserves none sees none. Each trial runs entirely on one
      node.
    - ``ray_address``: which Ray instance trials run on. ``None`` reuses a
      connection the process already has, else ``RAY_ADDRESS``, else starts
      a new local instance; ``"auto"`` or ``"host:6379"`` joins the cluster
      this machine belongs to. A set address conflicting with an existing
      connection (one the search did not make for that same address) fails
      ``fit``. Ray Client (``ray://``) addresses are not supported.

    Plain paths, ``file:`` URIs (local or shared-mount storage) and
    ``s3://`` URIs (S3-API object storage) work out of the box; any other
    scheme needs a backend registered with
    ``hpo_template.storage.register_backend`` before ``fit``. For ``s3://``,
    the endpoint and credentials come from the standard AWS environment and
    credential chain (e.g. ``AWS_ENDPOINT_URL``, ``AWS_*``); an ``s3://``
    ``artifact_location`` additionally needs boto3 (the ``s3`` extra).
    """

    _protocol: str  # "holdout" or "cv", set by each subclass

    @property
    def _estimator_type(self) -> str | None:
        return getattr(self.estimator, "_estimator_type", None)

    def __sklearn_tags__(self) -> Any:
        return self.estimator.__sklearn_tags__()

    def _clear_fitted_state(self) -> None:
        for name in (
            "cv_results_", "best_params_", "best_score_", "best_index_",
            "n_trials_", "scorer_", "parent_run_id_", "mode_run_",
            "fallback_reason_", "data_version_", "best_estimator_",
            "_refit_performed", "_client", "_tracking_uri", "_rows",
            "_fit_data", "_refit_seed", "_refit_config", "_stepwise",
            "_best_training_length", "_scorer_description",
            "_promotion_snapshot", "_test_digests", "_score_calls",
            "_last_test_score", "_promoted", "_promotion_outcome",
            "_promotion_conflict", "_resolved_resources", "_pruning_settings",
            "_device_adapter",
        ):
            self.__dict__.pop(name, None)

    # --- validation -----------------------------------------------------------

    def _validate_protocol(self) -> None:
        """Protocol-specific parameter checks; each subclass implements it."""
        raise NotImplementedError

    def _resolve_folds(self, X: Any, y: Any, groups: Any) -> tuple[list, str]:
        """Materialize the validation folds and describe the splitter.

        Returns ``(folds, splitter_description)``. Each subclass implements
        it; both check the fold count their protocol requires and that no
        side is empty. Runs before Ray is connected and before anything is
        recorded.
        """
        raise NotImplementedError

    def _pruning(self) -> tuning_mod.PruningSettings | None:
        """The session's pruning settings, or None without pruning support."""
        raise NotImplementedError

    def _validate_parameters(self) -> None:
        """Reject invalid sessions before anything is recorded."""
        if self.mode not in MODES:
            raise ValueError(
                f"unknown mode '{self.mode}'; valid modes: {', '.join(MODES)}"
            )
        if self.policy not in POLICIES:
            raise ValueError(
                f"unknown policy '{self.policy}'; valid policies: "
                f"{', '.join(POLICIES)}"
            )
        for name in ("n_trials", "n_seeds", "n_startup_trials"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative, "
                                 f"got {getattr(self, name)}")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(
                f"gamma must be in the valid range (0, 1], got {self.gamma}"
            )
        if self.promotion_margin < 0:
            raise ValueError(
                f"promotion_margin must be non-negative, "
                f"got {self.promotion_margin}"
            )
        if self.mode == "fresh" and self.n_trials < self.n_startup_trials:
            raise ValueError(
                f"n_trials must be at least n_startup_trials "
                f"({self.n_startup_trials}) for fresh mode, got {self.n_trials}"
            )
        if self.mode in ("warm", "greedy"):
            parents = list(self.parents)
            if not parents:
                raise ValueError(
                    f"parent runs are required for {self.mode} mode"
                )
            if self.n_seeds < 1:
                raise ValueError(
                    f"n_seeds must be at least 1, got {self.n_seeds}"
                )
            if self.mode == "warm" and \
                    self.n_trials < self.n_seeds + self.n_startup_trials:
                raise ValueError(
                    f"n_trials must be at least "
                    f"{self.n_seeds + self.n_startup_trials} (n_seeds + "
                    f"n_startup_trials) for warm mode, got {self.n_trials}"
                )
        for entry in self.parents:
            if not isinstance(entry, str):
                raise ValueError(
                    "parents must be parent run IDs (strings); pass "
                    "search.parent_run_id_ of a fitted search, got "
                    f"{type(entry).__name__}"
                )
        if self.max_concurrent_trials < 1:
            raise ValueError(
                f"max_concurrent_trials must be at least 1, "
                f"got {self.max_concurrent_trials}"
            )
        if self.resources_per_trial is not None:
            if not isinstance(self.resources_per_trial, dict):
                raise ValueError(
                    "resources_per_trial must be a dict of Ray resource "
                    f"requests, got {type(self.resources_per_trial).__name__}"
                )
            for resource, amount in self.resources_per_trial.items():
                if resource == "gpu":
                    if not _is_gpu_count(amount):
                        raise ValueError(
                            "resources_per_trial['gpu'] must be 0, a "
                            "fraction from 0.0001 up to but not including 1 "
                            "with at most four decimal places, or a whole "
                            f"number of GPUs, got {amount!r}"
                        )
                elif resource == "cpu":
                    if isinstance(amount, bool) or not isinstance(amount, int) \
                            or amount < 1:
                        raise ValueError(
                            "resources_per_trial['cpu'] must be a whole "
                            f"number of CPUs of at least 1, got {amount!r}"
                        )
                elif resource == "memory":
                    if isinstance(amount, bool) or not isinstance(
                        amount, (int, str)
                    ):
                        raise ValueError(
                            "resources_per_trial['memory'] must be a byte "
                            "count or a size string such as '4GB', got "
                            f"{amount!r}"
                        )
                    if isinstance(amount, int) and amount < 0:
                        raise ValueError(
                            "resources_per_trial['memory'] must be "
                            f"non-negative, got {amount!r}"
                        )
                    if isinstance(amount, str):
                        cluster.parse_size(amount)  # raises naming the value
                else:
                    raise ValueError(
                        f"unknown resource '{resource}' in "
                        "resources_per_trial; only 'cpu', 'memory' and "
                        "'gpu' are supported"
                    )
        self._resolved_resources = self._resolve_resources()
        if self.ray_address is not None:
            if not isinstance(self.ray_address, str):
                raise ValueError(
                    "ray_address must be a cluster address string such as "
                    f"'auto', got {type(self.ray_address).__name__}"
                )
            if not self.ray_address.strip():
                raise ValueError(
                    "ray_address must be a cluster address such as 'auto' "
                    "or 'host:6379', or None for RAY_ADDRESS / a local "
                    "instance; got an empty string"
                )
            if self.ray_address.startswith("ray://"):
                raise ValueError(cluster.RAY_CLIENT_ERROR)
        storage.check(self.artifact_location, self.storage_path)

    def _resolve_resources(self) -> dict[str, int | float]:
        """The private per-trial reservation (design D1); the parameter
        itself is never mutated, so ``get_params()`` returns what the user
        passed. A memory request of 0 (or none) reserves no memory."""
        given = self.resources_per_trial or {}
        resolved = {"cpu": given.get("cpu", 1)}
        memory = given.get("memory", 0)
        if isinstance(memory, str):
            memory = cluster.parse_size(memory)
        if memory:
            resolved["memory"] = memory
        gpu = given.get("gpu", 0)
        resolved["gpu"] = gpu if 0 < gpu < 1 else int(gpu)
        return resolved

    # --- fit ---------------------------------------------------------------------

    def fit(self, X: Any, y: Any = None, groups: Any = None) -> "_BaseSearch":
        """Run one session on (X, y); see the class docstring."""
        self._clear_fitted_state()
        # 1. Validate everything before anything is recorded.
        self._validate_parameters()
        self._validate_protocol()
        scorer_ = check_scoring(self.estimator, self.scoring)
        validate_distributions(
            self.estimator, self.param_distributions, self.param_defaults,
            self.mode,
        )
        gpu_session = self._resolved_resources["gpu"] > 0
        if not gpu_session:
            devices.reject_gpu_settings(
                self.estimator, self.param_distributions, self.param_defaults
            )
        # Materialize the folds once, on the driver, before Ray starts, so
        # every trial and the promotion refit use identical folds.
        folds, cv_description = self._resolve_folds(X, y, groups)
        scorer_description, scorer_complete = tracking.describe_scorer(self.scoring)
        # The pruning settings are resolved once here; nothing below reads
        # the constructor parameters again, so a later set_params cannot
        # desynchronize tuning, tracking, the refit or promotion.
        pruning = self._pruning()
        enable_pruning = pruning is not None and pruning.enabled
        max_iter = pruning.max_iter if pruning is not None else None
        grace_period = (
            pruning.grace_period if pruning is not None
            else tuning_mod.DEFAULT_GRACE_PERIOD
        )
        reduction_factor = (
            pruning.reduction_factor if pruning is not None
            else tuning_mod.DEFAULT_REDUCTION_FACTOR
        )
        # Resolve the step adapter once on the driver (design D1): it
        # ships in the trial payload, so trials use it directly and never
        # consult a worker-side registry (a registration in this process
        # applies to this session's trials; the adapter must be picklable,
        # i.e. defined in an importable module).
        step_adapter = None
        resolve = getattr(self.estimator, "resolve_step_adapter", None)
        if callable(resolve):
            step_adapter = resolve()
        if step_adapter is None and gpu_session:
            # Every final estimator gets device resolution (GPU design D5),
            # also one a StepwisePipeline cannot step through because it sits
            # in a nested pipeline; no match simply means none.
            step_adapter = resolve_step_adapter(
                devices.final_estimator(self.estimator)
            )
        # What the driver places its own models with; None resolves nothing.
        device_adapter = step_adapter if gpu_session else None
        # Connect to Ray and check the reservation is feasible, after the
        # cheap checks (so a typo fails without starting Ray) and still
        # before anything is recorded (designs D4/D5).
        connected_address = cluster.connect(self.ray_address)
        cluster.check_feasible(self._resolved_resources)
        storage_warning = self._shared_storage_warning()
        length_warning = self._declared_length_warning(
            step_adapter) if enable_pruning else None

        version = data_digest(X, y, groups)
        identity = promotion.estimator_identity(self.estimator)
        space_definition = serialize_distributions(
            self.param_distributions, self.param_defaults
        )
        sampler_seed, refit_seed = _derive_seeds(self.random_state)

        tracking_uri = _resolve_tracking_uri(self.tracking_uri)
        client = tracking.make_client(tracking_uri)
        experiment_id = tracking.ensure_experiment(
            client, self.experiment_name, self.artifact_location
        )
        resolved_artifact_location = storage.redact(storage.normalize_location(
            client.get_experiment(experiment_id).artifact_location
        ))
        # Ray needs an absolute local path; resolve it once so the recorded
        # location and the tuning config name the same destination. When the
        # parameter is unset, RAY_STORAGE supplies the location: resolving it
        # here and passing it explicitly keeps Ray off its deprecated
        # RAY_STORAGE branch (design D10).
        raw_storage_path = self.storage_path
        if raw_storage_path is None:
            raw_storage_path = os.environ.get("RAY_STORAGE") or None
        storage_path = (
            storage.absolutize_local(raw_storage_path)
            if raw_storage_path is not None else None
        )
        resolved_storage_path = tracking.resolve_storage_path(storage_path)

        # 2. Parent run first (design D2); everything below is recorded.
        info = tracking.ParentRunInfo(
            requested_mode=self.mode,
            n_seeds=self.n_seeds,
            n_startup_trials=self.n_startup_trials,
            n_trials=self.n_trials,
            gamma=self.gamma,
            protocol=self._protocol,
            enable_pruning=enable_pruning,
            max_iter=max_iter,
            grace_period=pruning.grace_period if pruning is not None else None,
            reduction_factor=(
                pruning.reduction_factor if pruning is not None else None
            ),
            parent_ids=list(self.parents),
            space_definition=space_definition,
            space_fingerprint=fingerprint(self.param_distributions,
                                          self.param_defaults),
            estimator_identity=identity,
            scorer_description=scorer_description,
            scorer_complete=scorer_complete,
            cv_description=cv_description,
            cv_folds_digest=tracking.folds_digest(folds),
            n_splits=len(folds),
            refit_random_state=refit_seed,
            data_version=version,
            data_label=self.data_label,
            feature_schema=feature_schema(X),
            artifact_location=resolved_artifact_location,
            storage_path=resolved_storage_path,
            max_concurrent_trials=self.max_concurrent_trials,
            resources_per_trial=json.dumps(
                {
                    "cpu": self._resolved_resources["cpu"],
                    "memory": self._resolved_resources.get("memory", 0),
                    "gpu": self._resolved_resources["gpu"],
                },
                sort_keys=True, separators=(",", ":"),
            ),
            ray_address=connected_address,
        )
        parent_id = tracking.open_parent(client, experiment_id, info)
        try:
            if enable_pruning and step_adapter is not None:
                # The step adapter this session trains through
                # (experiment-tracking spec); sessions without step-wise
                # training record no step adapter.
                client.set_tag(parent_id, tracking.STEP_ADAPTER_TAG,
                               step_adapter.name)
            warnings_to_record = [
                w for w in (storage_warning, length_warning) if w
            ]
            for message in warnings_to_record:
                warnings.warn(message, UserWarning, stacklevel=2)
            if warnings_to_record:
                client.set_tag(parent_id, tracking.WARNING_TAG,
                               " | ".join(warnings_to_record))
            # 3. A session whose promotion is bound to fail stops before
            # tuning.
            promotion.require_runnable_baseline(
                client, self.model_name,
                mode=self.mode,
                estimator=self.estimator,
                distributions=self.param_distributions,
                defaults=self.param_defaults,
                policy=self.policy,
                allow_no_baseline=self.allow_no_baseline,
            )

            # 4. Seeds for warm/greedy.
            mode_run, fallback_reason, seeds = self._select_seeds(
                client, parent_id
            )
            tracking.log_mode_resolution(client, parent_id, mode_run,
                                         fallback_reason)

            # 5. Tuning + trials table. The step budget reaches tuning and
            # outcome classification only when pruning is active: a
            # pruning-disabled session runs single fits, whose trials carry
            # explicit outcomes and must never compare steps.
            step_budget = max_iter if enable_pruning else None
            run_config = tracking.mlflow_run_config(
                tracking_uri, self.experiment_name, parent_id,
                verbose=self.verbose if isinstance(self.verbose, int) else 0,
                storage_path=storage_path,
            )
            _, recorder = tuning_mod.run_tuning(
                mode_run=mode_run,
                estimator=self.estimator,
                param_distributions=self.param_distributions,
                X=X, y=y, folds=folds, scorer=scorer_,
                n_trials=self.n_trials,
                seeds=seeds,
                n_startup_trials=self.n_startup_trials,
                sampler_seed=sampler_seed,
                enable_pruning=enable_pruning,
                max_iter=step_budget,
                grace_period=grace_period,
                reduction_factor=reduction_factor,
                max_concurrent_trials=self.max_concurrent_trials,
                resources_per_trial=self._resolved_resources,
                return_train_score=self.return_train_score,
                error_score=self.error_score,
                run_config=run_config,
                step_adapter=step_adapter,
            )
            provenance_by_trial = tracking.match_seed_provenance(recorder, seeds)
            tracking.tag_child_runs(
                client, parent_id, recorder,
                max_iter=step_budget,
                provenance_by_trial=provenance_by_trial,
                trial_cpus=self._resolved_resources["cpu"],
                trial_gpus=self._resolved_resources["gpu"],
            )
            rows = tracking.build_trials_rows(
                recorder,
                data_version=version,
                max_iter=step_budget,
                provenance_by_trial=provenance_by_trial,
            )
            tracking.log_trials_table(client, parent_id, rows)

            # 6. No completed trial means no best config: fail, whether or
            # not refit is enabled.
            completed = [r for r in rows if r.outcome == "completed"]
            if not completed:
                raise ValueError(
                    "no trial completed in this session; cannot select a "
                    "best config"
                )
            eligible = [
                i for i, r in enumerate(rows)
                if r.outcome == "completed" and r.metric is not None
                and r.metric == r.metric  # not NaN
            ]
            if not eligible:
                raise ValueError(
                    "no completed trial produced a usable score; cannot "
                    "select a best config"
                )

            # 7. Refit the best completed config on all of X.
            best_pos = max(eligible, key=lambda i: rows[i].metric)
            best_row = rows[best_pos]
            best_estimator = None
            refit_config = dict(best_row.config)
            if self.refit:
                best_estimator = clone(self.estimator).set_params(**refit_config)
                refit_config.update(
                    promotion.apply_refit_seed(best_estimator, refit_seed)
                )
                trained = devices.train_on_driver(
                    best_estimator, device_adapter,
                    lambda: (
                        best_estimator.fit_with_length(
                            X, y, int(best_row.best_step))
                        if enable_pruning else best_estimator.fit(X, y)
                    ),
                    "best estimator's refit",
                )
                client.log_param(parent_id, "refit_device", trained.device)
                if trained.warning:
                    warnings.warn(trained.warning, UserWarning, stacklevel=2)
                    tracking.add_warning(client, parent_id, trained.warning)

            # 8. Prepare every fitted result before completing the parent run.
            cv_results = self._build_cv_results(rows, recorder)
            promotion_snapshot = {
                "estimator": clone(self.estimator),
                "param_distributions": dict(self.param_distributions),
                "param_defaults": (
                    dict(self.param_defaults) if self.param_defaults else None
                ),
                "policy": self.policy,
                "promotion_margin": self.promotion_margin,
                "allow_no_baseline": self.allow_no_baseline,
            }
            tracking.finish_parent(client, parent_id)
        except BaseException as exc:
            tracking.fail_parent(client, parent_id, exc)
            raise

        self.cv_results_ = cv_results
        self.best_params_ = dict(best_row.config)
        self.best_score_ = best_row.metric
        self.best_index_ = best_pos
        self.n_trials_ = len(rows)
        self.scorer_ = scorer_
        self.parent_run_id_ = parent_id
        self.mode_run_ = mode_run
        self.fallback_reason_ = fallback_reason
        self.data_version_ = version
        if best_estimator is not None:
            self.best_estimator_ = best_estimator
        else:
            # A refit=False fit must not leave an earlier session's model
            # visible next to this session's results.
            self.__dict__.pop("best_estimator_", None)
        self._refit_performed = best_estimator is not None
        self._client = client
        self._tracking_uri = tracking_uri
        self._rows = rows
        self._fit_data = (X, y, groups, folds)
        self._refit_seed = refit_seed
        self._refit_config = refit_config
        self._pruning_settings = pruning
        self._device_adapter = device_adapter
        self._stepwise = enable_pruning
        self._best_training_length = (
            int(best_row.best_step) if enable_pruning else None
        )
        self._scorer_description = scorer_description
        # Promotion uses the configuration the session was fitted with, so
        # later set_params calls cannot desynchronize the registry.
        self._promotion_snapshot = promotion_snapshot
        self._test_digests: set[str] = set()
        self._score_calls = 0
        self._last_test_score: float | None = None
        self._promoted = False
        self._promotion_outcome = None
        self._promotion_conflict = False
        return self

    def _shared_storage_warning(self) -> str | None:
        """The multi-node/local-storage warning, or None (design D8).

        A warning, not a failure: the local path may be an NFS mount shared
        by every node.
        """
        nodes = cluster.alive_nodes()
        if len(nodes) <= 1:
            return None
        effective = self.storage_path or os.environ.get("RAY_STORAGE")
        if not storage.is_local(effective):
            return None
        return (
            f"this session runs on a cluster with {len(nodes)} alive "
            "nodes, but Ray Tune writes per-trial results to local "
            "storage, which nodes do not share; set storage_path (and "
            "tracking_uri) to a location every node can reach, or ignore "
            "this warning if the path is a shared mount such as NFS"
        )

    def _declared_length_warning(self, step_adapter: Any) -> str | None:
        """The fixed-length-above-the-budget warning, or None (design D8).

        Applies when pruning is enabled, the adapter declares a training
        length, and the exact pipeline parameter controlling it is not
        searched: membership is checked against the bare length parameter
        prefixed with the pipeline's final step name (``model__n_estimators``
        for a final step named ``model``), not a bare or suffix match.
        Protocol adapters expose no length parameter, so a protocol
        estimator's declared length is always fixed.
        """
        if step_adapter is None:
            return None
        final = (
            self.estimator.steps[-1][1]
            if hasattr(self.estimator, "steps")
            else self.estimator
        )
        declared = step_adapter.declared_length(final)
        if declared is None:
            return None
        bare = step_adapter.length_param
        if bare is not None:
            final_name = (
                self.estimator.steps[-1][0]
                if hasattr(self.estimator, "steps") else None
            )
            if final_name is not None and \
                    f"{final_name}__{bare}" in self.param_distributions:
                return None  # searched: not a fixed length
        budget = getattr(self, "max_iter", None)
        if budget is None or declared <= budget:
            return None
        return (
            f"the final estimator's configured training length is "
            f"{declared} steps but the pruning budget max_iter is "
            f"{budget}: training stops at {budget} of the {declared} "
            f"steps; set max_iter to at least the declared length "
            f"({declared}) or search the length"
        )

    def _select_seeds(
        self, client: Any, parent_id: str
    ) -> tuple[str, str | None, list[Candidate]]:
        """Seed selection per mode (design D2 step 5, D5)."""
        if self.mode == "fresh":
            return "fresh", None, []
        sessions = [
            tracking.load_parent_session(client, pid) for pid in self.parents
        ]
        if self.mode == "greedy":
            # Greedy ignores the search space: configs are selected and
            # retrained verbatim, checked only against the estimator.
            selection = select_seeds(
                [(s.meta, s.rows) for s in sessions],
                n=self.n_seeds, gamma=self.gamma, distributions=None,
            )
            seeds = selection.seeds
            if not seeds:
                raise ValueError(
                    "greedy session has no usable seed configs"
                )
            for candidate in seeds:
                probe = clone(self.estimator)
                for name, value in candidate.config.items():
                    try:
                        probe.set_params(**{name: value})
                    except ValueError as exc:
                        raise ValueError(
                            f"greedy seed config from parent session "
                            f"{candidate.session_id} rejected by the "
                            f"estimator: parameter '{name}': {exc}"
                        ) from exc
            self._log_seed_selection(client, parent_id, selection)
            return "greedy", None, seeds

        # warm
        current_identity = promotion.estimator_identity(self.estimator)
        force_reasons = []
        defaults_by_session: dict[str, dict[str, Any]] = {}
        for loaded in sessions:
            if loaded.estimator_identity != current_identity:
                force_reasons.append(
                    f"parent session {loaded.meta.session_id}: estimator "
                    "changed"
                )
                continue
            compat = check_compatibility(
                loaded.space, self.param_distributions, self.param_defaults,
                self.policy,
            ).with_parent(loaded.meta.session_id)
            if compat.force_fresh:
                force_reasons.append(compat.reason or "incompatible search space")
            defaults_by_session[loaded.meta.session_id] = compat.added_defaults

        if force_reasons:
            return "fresh", "; ".join(force_reasons), []

        selection = select_seeds(
            [(s.meta, s.rows) for s in sessions],
            n=self.n_seeds, gamma=self.gamma,
            distributions=self.param_distributions,
            defaults_by_session=defaults_by_session,
        )
        self._log_seed_selection(client, parent_id, selection)
        if not selection.seeds:
            return "fresh", "no usable seeds", []
        return "warm", None, selection.seeds

    def _log_seed_selection(self, client: Any, parent_id: str,
                            selection: Any) -> None:
        if selection.drops:
            # The spec requires recording each drop with the
            # hyperparameter that caused it.
            client.log_param(
                parent_id, "seed_drops",
                json.dumps([
                    {
                        "parent_session_id": d.session_id,
                        "source_trial": d.trial_id,
                        "hyperparameter": d.hyperparameter,
                    }
                    for d in selection.drops
                ]),
            )
            client.log_param(parent_id, "seed_dropped", len(selection.drops))
        if selection.shortfall:
            client.log_param(parent_id, "seed_shortfall", selection.shortfall)

    def _build_cv_results(self, rows: list, recorder: Any) -> dict[str, Any]:
        n = len(rows)
        completed = [
            i for i, r in enumerate(rows)
            if r.outcome == "completed" and r.metric is not None
            and r.metric == r.metric  # not NaN
        ]
        scores = np.array(
            [r.metric if r.metric is not None else np.nan for r in rows],
            dtype=float,
        )
        ranks = np.full(n, n, dtype=int)
        ordered = sorted(completed, key=lambda i: -scores[i])
        rank = 0
        for pos, i in enumerate(ordered):
            if pos == 0 or scores[i] < scores[ordered[pos - 1]]:
                rank = pos + 1
            ranks[i] = rank

        results: dict[str, Any] = {
            "params": [dict(r.config) for r in rows],
            "mean_test_score": scores,
            "rank_test_score": ranks,
            "outcome": [r.outcome for r in rows],
            "training_length": [r.training_length for r in rows],
            "seed_source": [r.provenance for r in rows],
        }
        split_scores = [rec.split_scores for rec in recorder.records]
        n_splits = max((len(s) for s in split_scores), default=0)
        stds = np.array(
            [float(np.std(s)) if s else np.nan for s in split_scores]
        )
        results["std_test_score"] = stds
        for j in range(n_splits):
            results[f"split{j}_test_score"] = np.array(
                [s[j] if j < len(s) else np.nan for s in split_scores]
            )
        if self.return_train_score:
            train_scores = [rec.split_train_scores for rec in recorder.records]
            results["mean_train_score"] = np.array(
                [float(np.mean(s)) if s else np.nan for s in train_scores]
            )
            for j in range(n_splits):
                results[f"split{j}_train_score"] = np.array(
                    [s[j] if j < len(s) else np.nan for s in train_scores]
                )
        return results

    # --- delegation and post-fit steps -------------------------------------------

    def _check_refit(self) -> None:
        check_is_fitted(self, "parent_run_id_")
        if not getattr(self, "_refit_performed", False):
            raise ValueError(
                "this search was fitted with refit=False, so "
                "best_estimator_, prediction, score and promote are "
                "unavailable; refit is disabled"
            )

    @property
    def classes_(self) -> np.ndarray:
        self._check_refit()
        return self.best_estimator_.classes_

    def predict(self, X: Any) -> Any:
        self._check_refit()
        return self.best_estimator_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        self._check_refit()
        return self.best_estimator_.predict_proba(X)

    @available_if(_best_estimator_has("decision_function"))
    def decision_function(self, X: Any) -> Any:
        self._check_refit()
        return self.best_estimator_.decision_function(X)

    def transform(self, X: Any) -> Any:
        self._check_refit()
        return self.best_estimator_.transform(X)

    def score(self, X_test: Any, y_test: Any) -> float:
        """Score ``best_estimator_`` on held-out data; log it to the run."""
        self._check_refit()
        client = self._client
        try:
            value = float(self.scorer_(self.best_estimator_, X_test, y_test))
            digest = log_dataset_input(
                client, self.parent_run_id_, X_test, y_test,
                name="test", context="test",
            )
            self._test_digests.add(digest)
            tracking.log_test_score(
                client, self.parent_run_id_, value,
                scorer_description=self._scorer_description,
                step=self._score_calls,
            )
            self._score_calls += 1
            self._last_test_score = value
            return value
        except Exception as exc:
            tracking.mark_score_error(client, self.parent_run_id_, exc)
            raise

    def promote(self, X_test: Any, y_test: Any) -> promotion.PromotionOutcome:
        """Refit the champion on the retained fit data, compare on test data,
        and register the winner (design D8)."""
        self._check_refit()
        if self.model_name is None:
            raise ValueError(
                "promotion requires a registered model name; construct the "
                "search with model_name=..."
            )
        if self._promoted:
            raise ValueError(
                "this fitted search was already promoted; each fitted "
                "session can be promoted at most once"
            )
        client = self._client
        try:
            # The lock is held from the promotion-state check through the
            # update, so a concurrent second call rejects this session
            # instead of publishing twice.
            # A conflict's replay writes to the model the conflict happened
            # on, so it holds that model's lock even if model_name changed.
            conflict = getattr(self, "_promotion_conflict", False)
            lock_model = (conflict.get("model_name", self.model_name)
                          if isinstance(conflict, dict) else self.model_name)
            with promotion.promotion_lock(lock_model, self._tracking_uri):
                if self._promoted:
                    raise ValueError(
                        "this fitted search was already promoted; each "
                        "fitted session can be promoted at most once"
                    )
                # Checked under the lock: a call that waited here while
                # another call hit a conflict must not publish. The conflict
                # marking is repeated (idempotently) so that writes a failure
                # left unfinished are completed; nothing else is written.
                conflict = getattr(self, "_promotion_conflict", False)
                if conflict:
                    if isinstance(conflict, dict) and "model_name" in conflict:
                        promotion.mark_conflict(client, self, **conflict)
                    raise ValueError(promotion.CONFLICTED_SESSION_MESSAGE)
                self._check_fit_data_intact()
                digest = data_digest(X_test, y_test)
                if digest not in self._test_digests:
                    log_dataset_input(
                        client, self.parent_run_id_, X_test, y_test,
                        name="test", context="test",
                    )
                    self._test_digests.add(digest)
                outcome = promotion.promote_search(
                    client, self, X_test, y_test, test_data_version=digest
                )
                self._promoted = True
                self._promotion_outcome = outcome
                return outcome
        except Exception as exc:
            tracking.mark_promotion_error(client, self.parent_run_id_, exc)
            raise

    def _check_fit_data_intact(self) -> None:
        """Reject promotion if the data retained by ``fit`` was mutated."""
        X, y, groups, _ = self._fit_data
        if data_digest(X, y, groups) != self.data_version_:
            raise ValueError(
                "the training data retained by fit was modified after "
                "fitting; promotion refits must use exactly the data the "
                "session tuned on — re-fit the search on the intended data"
            )

    def summary(self) -> None:
        """Print a session report: modes, data, trials, scores, decision."""
        check_is_fitted(self, "parent_run_id_")
        rows = self._rows
        counts = {
            outcome: sum(1 for r in rows if r.outcome == outcome)
            for outcome in ("completed", "pruned", "failed")
        }
        lines = [
            f"session:     {self.parent_run_id_}",
            f"mode:        requested={self.mode} run={self.mode_run_}"
            + (f" (fallback: {self.fallback_reason_})"
               if self.fallback_reason_ else ""),
            f"data:        version={self.data_version_}"
            + (f" label={self.data_label}" if self.data_label else ""),
            f"trials:      {counts['completed']} completed, "
            f"{counts['pruned']} pruned, {counts['failed']} failed",
            f"best score:  {self.best_score_:.4f}"
            if self.best_score_ is not None else "best score:  n/a",
        ]
        if self._last_test_score is not None:
            lines.append(f"test score:  {self._last_test_score:.4f}")
        outcome = self._promotion_outcome
        if outcome is not None:
            def fmt(x: float | None) -> str:
                return "n/a" if x is None else f"{x:.4f}"

            lines.append(
                f"promotion:   {outcome.decision} "
                f"(champion version {outcome.champion_version}; "
                f"champion={fmt(outcome.champion_test)} "
                f"challenger={fmt(outcome.challenger_test)})"
            )
        print("\n".join(lines))


# --- the two search estimators ----------------------------------------------------


def _n_rows(X: Any) -> int:
    return X.shape[0] if hasattr(X, "shape") else len(X)


class HoldoutSearch(_BaseSearch):
    """A search estimator scoring every trial on one train/validation split.

    A fresh/warm/greedy HPO session (see ``_BaseSearch``) whose trials are
    each scored on a single holdout split, with ASHA pruning on by default:
    trials train step by step, report their validation score along the way,
    and poor trials are stopped early.

    ``validation`` accepts a fraction strictly between 0 and 1 (default
    0.2): the last ``ceil(fraction * n_rows)`` rows, in the order given, are
    the validation rows — never shuffled or stratified (Keras's
    ``validation_split`` convention, chosen for temporally ordered data).
    It also accepts a splitter yielding exactly one split (e.g.
    ``StratifiedShuffleSplit(n_splits=1)``, ``GroupShuffleSplit(n_splits=1)``
    for grouped data, or a ``PredefinedSplit`` built from
    ``temporal_split``) or an iterable holding exactly one train/validation
    index pair. Integers, booleans and ``None`` are rejected, a fraction
    combined with ``groups`` is an error, and anything yielding more than
    one split is an error pointing to :class:`CVSearch`.

    ``enable_pruning`` (default True) requires a step-wise estimator (a
    ``StepwisePipeline`` whose final estimator trains step by step); with
    ``enable_pruning=False`` every trial is a single fit and nothing is
    pruned. ``max_iter`` is the search's step budget — counted in whatever
    one step is for the final estimator (a boosting round, a
    ``partial_fit`` pass, an epoch) — not the estimator's own setting, and
    the pruning schedule's ceiling: it should be at least the final
    estimator's declared training length (``n_estimators``, a protocol
    estimator's declared epochs), because training — and so pruning —
    stops at ``max_iter`` either way; ``fit`` warns when a fixed declared
    length exceeds it (a searched length is not warned about). For
    LightGBM and XGBoost finals, training also ends at the estimator's own
    length (a fixed or searched ``n_estimators``) or its configured early
    stopping (measured on the scorer value), whichever comes first; for
    ``partial_fit`` finals, training runs exactly ``max_iter`` passes.
    ``grace_period`` is the number of steps every trial runs before it can
    be pruned and ``reduction_factor`` the schedule's rung factor. With
    pruning enabled, a trial's score is the best it reported at any step,
    and the refit trains for that step's length — so holdout best scores
    are not directly comparable with cross-validation scores.

    The remaining parameters (scoring, sessions and modes, parents and
    seeds, tracking, storage, concurrency and clusters) are documented on
    ``_BaseSearch`` and shared with :class:`CVSearch`.
    """

    _protocol = "holdout"

    def __init__(
        self,
        estimator: Any,
        param_distributions: dict,
        *,
        # mirrored from OptunaSearchCV
        validation: Any = DEFAULT_VALIDATION,
        scoring: Any = None,
        n_trials: int = DEFAULT_N_TRIALS,
        enable_pruning: bool = True,
        max_iter: int = DEFAULT_MAX_ITER,
        refit: bool = True,
        random_state: Any = None,
        error_score: Any = DEFAULT_ERROR_SCORE,
        return_train_score: bool = False,
        verbose: int = 0,
        # template
        mode: str = DEFAULT_MODE,
        parents: Any = DEFAULT_PARENTS,
        n_seeds: int = DEFAULT_N_SEEDS,
        n_startup_trials: int = DEFAULT_N_STARTUP_TRIALS,
        gamma: float = DEFAULT_GAMMA,
        param_defaults: dict | None = None,
        policy: str = DEFAULT_POLICY,
        tracking_uri: str | None = None,
        experiment_name: str = DEFAULT_EXPERIMENT_NAME,
        model_name: str | None = None,
        promotion_margin: float = DEFAULT_PROMOTION_MARGIN,
        allow_no_baseline: bool = False,
        data_label: str | None = None,
        artifact_location: str | None = None,
        storage_path: str | None = None,
        max_concurrent_trials: int = DEFAULT_MAX_CONCURRENT_TRIALS,
        resources_per_trial: dict | None = None,
        ray_address: str | None = None,
        grace_period: int = tuning_mod.DEFAULT_GRACE_PERIOD,
        reduction_factor: int = tuning_mod.DEFAULT_REDUCTION_FACTOR,
    ):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.validation = validation
        self.scoring = scoring
        self.n_trials = n_trials
        self.enable_pruning = enable_pruning
        self.max_iter = max_iter
        self.refit = refit
        self.random_state = random_state
        self.error_score = error_score
        self.return_train_score = return_train_score
        self.verbose = verbose
        self.mode = mode
        self.parents = parents
        self.n_seeds = n_seeds
        self.n_startup_trials = n_startup_trials
        self.gamma = gamma
        self.param_defaults = param_defaults
        self.policy = policy
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.promotion_margin = promotion_margin
        self.allow_no_baseline = allow_no_baseline
        self.data_label = data_label
        self.artifact_location = artifact_location
        self.storage_path = storage_path
        self.max_concurrent_trials = max_concurrent_trials
        self.resources_per_trial = resources_per_trial
        self.ray_address = ray_address
        self.grace_period = grace_period
        self.reduction_factor = reduction_factor

    def _validate_protocol(self) -> None:
        # The ASHA settings are validated whether or not pruning is
        # enabled, matching their unconditional recording.
        for name in ("max_iter", "grace_period", "reduction_factor"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(
                value, numbers.Integral
            ):
                raise ValueError(
                    f"{name} must be a whole number, got {value!r}"
                )
        if self.max_iter < 1:
            raise ValueError(
                f"max_iter must be at least 1, got {self.max_iter}"
            )
        if self.grace_period < 1:
            raise ValueError(
                f"grace_period must be at least 1, got {self.grace_period}"
            )
        if self.grace_period > self.max_iter:
            raise ValueError(
                f"grace_period must be at most max_iter ({self.max_iter}), "
                f"got {self.grace_period}"
            )
        if self.reduction_factor < 2:
            raise ValueError(
                f"reduction_factor must be at least 2, "
                f"got {self.reduction_factor}"
            )
        if not self.enable_pruning:
            return
        supports = getattr(self.estimator, "supports_steps", None)
        if not (callable(supports) and supports()):
            final = (
                self.estimator.steps[-1][1]
                if hasattr(self.estimator, "steps")
                else self.estimator
            )
            from hpo_template.stepwise import (
                _skorch_rejection,
                not_stepwise_message,
            )

            skorch_message = _skorch_rejection(final)
            if skorch_message is not None:
                raise ValueError(
                    "enable_pruning requires a step-wise estimator, but "
                    + skorch_message + "; or use enable_pruning=False"
                )
            raise ValueError(
                "enable_pruning requires a step-wise estimator, but "
                + not_stepwise_message(final).replace(
                    "or fit with enable_pruning=False",
                    "use enable_pruning=False, or CVSearch for "
                    "cross-validation without pruning",
                )
            )

    def _resolve_folds(self, X: Any, y: Any, groups: Any) -> tuple[list, str]:
        validation = self.validation
        if validation is None or isinstance(
            validation, (bool, np.bool_, numbers.Integral)
        ):
            raise ValueError(
                f"validation={validation!r} is not a valid holdout "
                "validation: use a fraction strictly between 0 and 1, a "
                "splitter yielding exactly one split, or an iterable "
                "holding exactly one train/validation index pair (for k "
                "folds, use CVSearch)"
            )
        if isinstance(validation, numbers.Real):
            if not 0.0 < float(validation) < 1.0:
                raise ValueError(
                    "a fraction validation must be strictly between 0 "
                    f"and 1, got {validation!r}"
                )
            if groups is not None:
                raise ValueError(
                    "a fraction validation ignores groups; pass a "
                    "group-aware single-split splitter instead, such as "
                    "GroupShuffleSplit(n_splits=1)"
                )
            check_consistent_length(X, y)
            n = _n_rows(X)
            # ceil(round(...)) so floating-point error never adds a row:
            # 0.07 * 400 is 28.000000000000004, but the answer is 28.
            n_val = math.ceil(round(float(validation) * n, 9))
            folds = [(np.arange(n - n_val), np.arange(n - n_val, n))]
            description = f"holdout(fraction={float(validation):.10g})"
        else:
            cv_ = check_cv(validation, y=y,
                           classifier=is_classifier(self.estimator))
            # Consume at most two splits: a multi-fold splitter (e.g.
            # LeaveOneOut on a large frame) is rejected without
            # materializing and holding every fold's index arrays.
            folds = list(itertools.islice(cv_.split(X, y, groups), 2))
            description = tracking.describe_cv(validation)
        if not folds:
            raise ValueError(
                "the holdout search needs exactly one validation split, "
                "but validation yields none"
            )
        if len(folds) > 1:
            raise ValueError(
                "the holdout search needs exactly one validation split, "
                "but validation yields several; multi-fold validation "
                "uses the cross-validation search (CVSearch)"
            )
        train_idx, val_idx = folds[0]
        if len(train_idx) == 0:
            raise ValueError(
                "the holdout validation split has an empty training side"
            )
        if len(val_idx) == 0:
            raise ValueError(
                "the holdout validation split has an empty validation side"
            )
        return folds, description

    def _pruning(self) -> tuning_mod.PruningSettings:
        return tuning_mod.PruningSettings(
            enabled=self.enable_pruning,
            max_iter=self.max_iter,
            grace_period=self.grace_period,
            reduction_factor=self.reduction_factor,
        )


class CVSearch(_BaseSearch):
    """A search estimator scoring every trial over the folds of ``cv``.

    A fresh/warm/greedy HPO session (see ``_BaseSearch``) whose trials are
    each trained once per fold and scored as the mean of the per-fold
    scores. ``cv`` accepts everything scikit-learn's ``check_cv`` accepts:
    an integer (``None`` means 5-fold; an integer with a classifier
    stratifies), a splitter object, or an iterable of train/validation
    index pairs. ``groups`` passed to ``fit(X, y, groups=...)`` reach
    group-aware splitters.

    There is no pruning: every trial is a single fit per fold and nothing
    is stopped early. For step-by-step training with ASHA pruning on a
    single validation split, use :class:`HoldoutSearch`.

    The remaining parameters (scoring, sessions and modes, parents and
    seeds, tracking, storage, concurrency and clusters) are documented on
    ``_BaseSearch`` and shared with :class:`HoldoutSearch`.
    """

    _protocol = "cv"

    def __init__(
        self,
        estimator: Any,
        param_distributions: dict,
        *,
        # mirrored from OptunaSearchCV
        cv: Any = None,
        scoring: Any = None,
        n_trials: int = DEFAULT_N_TRIALS,
        refit: bool = True,
        random_state: Any = None,
        error_score: Any = DEFAULT_ERROR_SCORE,
        return_train_score: bool = False,
        verbose: int = 0,
        # template
        mode: str = DEFAULT_MODE,
        parents: Any = DEFAULT_PARENTS,
        n_seeds: int = DEFAULT_N_SEEDS,
        n_startup_trials: int = DEFAULT_N_STARTUP_TRIALS,
        gamma: float = DEFAULT_GAMMA,
        param_defaults: dict | None = None,
        policy: str = DEFAULT_POLICY,
        tracking_uri: str | None = None,
        experiment_name: str = DEFAULT_EXPERIMENT_NAME,
        model_name: str | None = None,
        promotion_margin: float = DEFAULT_PROMOTION_MARGIN,
        allow_no_baseline: bool = False,
        data_label: str | None = None,
        artifact_location: str | None = None,
        storage_path: str | None = None,
        max_concurrent_trials: int = DEFAULT_MAX_CONCURRENT_TRIALS,
        resources_per_trial: dict | None = None,
        ray_address: str | None = None,
    ):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.cv = cv
        self.scoring = scoring
        self.n_trials = n_trials
        self.refit = refit
        self.random_state = random_state
        self.error_score = error_score
        self.return_train_score = return_train_score
        self.verbose = verbose
        self.mode = mode
        self.parents = parents
        self.n_seeds = n_seeds
        self.n_startup_trials = n_startup_trials
        self.gamma = gamma
        self.param_defaults = param_defaults
        self.policy = policy
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.model_name = model_name
        self.promotion_margin = promotion_margin
        self.allow_no_baseline = allow_no_baseline
        self.data_label = data_label
        self.artifact_location = artifact_location
        self.storage_path = storage_path
        self.max_concurrent_trials = max_concurrent_trials
        self.resources_per_trial = resources_per_trial
        self.ray_address = ray_address

    def _validate_protocol(self) -> None:
        pass  # no protocol-specific parameters

    def _resolve_folds(self, X: Any, y: Any, groups: Any) -> tuple[list, str]:
        cv_ = check_cv(cv=self.cv, y=y, classifier=is_classifier(self.estimator))
        folds = list(cv_.split(X, y, groups))
        if not folds:
            raise ValueError("cv yields no folds")
        for train_idx, val_idx in folds:
            if len(train_idx) == 0 or len(val_idx) == 0:
                raise ValueError(
                    "cv yields a fold with an empty training or "
                    "validation side"
                )
        return folds, tracking.describe_cv(cv_)

    def _pruning(self) -> None:
        return None
