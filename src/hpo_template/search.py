"""HPOSearchCV: the scikit-learn-style search estimator (designs D1/D2).

The public flow reads like scikit-learn: construct with an estimator and
Optuna distributions, ``fit(X, y)`` to run one session (seed selection, Ray
Tune + Optuna + ASHA, MLflow parent/child runs, trials table, refit of the
best config), then ``score``/``promote`` on held-out data and inspect the
fitted attributes.

``__init__`` only stores arguments (scikit-learn convention), so
``get_params``/``set_params``/``clone`` work; all validation happens in
``fit``, before anything is recorded.
"""

from __future__ import annotations

import json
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
from sklearn.utils.validation import check_is_fitted

from hpo_template import cluster, promotion, storage, tracking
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


def _best_estimator_has(attr: str) -> Any:
    def check(search: "HPOSearchCV") -> bool:
        search._check_refit()
        return hasattr(search.best_estimator_, attr)

    return check


class HPOSearchCV(MetaEstimatorMixin, BaseEstimator):
    """A search estimator running fresh/warm/greedy HPO sessions.

    Storage parameters (URIs, validated when ``fit`` is called):

    - ``artifact_location``: where MLflow stores the session's artifacts
      (the trials table, and the models logged by ``promote``). ``None``
      uses the tracking store's default location.
    - ``storage_path``: where Ray Tune writes per-trial results. ``None``
      uses Ray's default (``RAY_STORAGE``, else ``~/ray_results``).

    Concurrency and cluster parameters (validated when ``fit`` is called):

    - ``max_concurrent_trials``: how many trials run at once (default 4).
    - ``resources_per_trial``: what each trial reserves while it runs, as
      ``{"cpu": m, "memory": k}`` — ``cpu`` a whole number ≥ 1, ``memory``
      bytes or a size string such as ``"4GB"``/``"4GiB"``. ``None`` reserves
      1 CPU. Each trial runs entirely on one node.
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

    def __init__(
        self,
        estimator: Any,
        param_distributions: dict,
        *,
        # mirrored from OptunaSearchCV
        cv: Any = None,
        scoring: Any = None,
        n_trials: int = 10,
        enable_pruning: bool = False,
        max_iter: int = 1000,
        refit: bool = True,
        random_state: Any = None,
        error_score: Any = np.nan,
        return_train_score: bool = False,
        verbose: int = 0,
        # template
        mode: str = "fresh",
        parents: Any = (),
        n_seeds: int = 1,
        n_startup_trials: int = 0,
        gamma: float = 0.8,
        param_defaults: dict | None = None,
        policy: str = "defaults",
        tracking_uri: str | None = None,
        experiment_name: str = "hpo_template",
        model_name: str | None = None,
        promotion_margin: float = 0.0,
        allow_no_baseline: bool = False,
        data_label: str | None = None,
        artifact_location: str | None = None,
        storage_path: str | None = None,
        max_concurrent_trials: int = 4,
        resources_per_trial: dict | None = None,
        ray_address: str | None = None,
        grace_period: int = 10,
        reduction_factor: int = 3,
    ):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.cv = cv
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
            "_promotion_conflict", "_resolved_resources",
        ):
            self.__dict__.pop(name, None)

    # --- validation -----------------------------------------------------------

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
                    raise ValueError(
                        "resources_per_trial supports only CPU and memory "
                        f"reservations for now, got a 'gpu' request: "
                        f"{amount!r}"
                    )
                if resource == "cpu":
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
                        "resources_per_trial; only 'cpu' and 'memory' are "
                        "supported"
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

    def _resolve_resources(self) -> dict[str, int]:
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
        return resolved

    def _validate_pruning(self, cv_: Any, X: Any, y: Any, groups: Any) -> None:
        if not self.enable_pruning:
            return
        supports = getattr(self.estimator, "supports_steps", None)
        if not (callable(supports) and supports()):
            final = (
                self.estimator.steps[-1][1]
                if hasattr(self.estimator, "steps")
                else self.estimator
            )
            raise ValueError(
                f"enable_pruning requires a step-wise estimator, but the "
                f"final estimator '{type(final).__name__}' cannot train step "
                "by step (use StepwisePipeline with a LightGBM or "
                "partial_fit final); use enable_pruning=False otherwise"
            )
        n_splits = cv_.get_n_splits(X, y, groups)
        if n_splits != 1:
            raise ValueError(
                f"enable_pruning needs a single validation split, but cv "
                f"yields {n_splits} folds; use enable_pruning=False with "
                "cross-validation"
            )

    # --- fit ---------------------------------------------------------------------

    def fit(self, X: Any, y: Any = None, groups: Any = None) -> "HPOSearchCV":
        """Run one session on (X, y); see the class docstring."""
        self._clear_fitted_state()
        # 1. Validate everything before anything is recorded.
        self._validate_parameters()
        cv_ = check_cv(cv=self.cv, y=y, classifier=is_classifier(self.estimator))
        scorer_ = check_scoring(self.estimator, self.scoring)
        validate_distributions(
            self.estimator, self.param_distributions, self.param_defaults,
            self.mode,
        )
        self._validate_pruning(cv_, X, y, groups)
        scorer_description, scorer_complete = tracking.describe_scorer(self.scoring)
        # Connect to Ray and check the reservation is feasible, after the
        # cheap checks (so a typo fails without starting Ray) and still
        # before anything is recorded (designs D4/D5).
        connected_address = cluster.connect(self.ray_address)
        cluster.check_feasible(self._resolved_resources)
        storage_warning = self._shared_storage_warning()

        # 2. Materialize folds once, on the driver, so every trial and the
        # promotion refit use identical folds.
        folds = list(cv_.split(X, y, groups))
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

        # 3. Parent run first (design D2); everything below is recorded.
        info = tracking.ParentRunInfo(
            requested_mode=self.mode,
            n_seeds=self.n_seeds,
            n_startup_trials=self.n_startup_trials,
            n_trials=self.n_trials,
            gamma=self.gamma,
            enable_pruning=self.enable_pruning,
            max_iter=self.max_iter,
            grace_period=self.grace_period,
            reduction_factor=self.reduction_factor,
            parent_ids=list(self.parents),
            space_definition=space_definition,
            space_fingerprint=fingerprint(self.param_distributions,
                                          self.param_defaults),
            estimator_identity=identity,
            scorer_description=scorer_description,
            scorer_complete=scorer_complete,
            cv_description=tracking.describe_cv(cv_),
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
                },
                sort_keys=True, separators=(",", ":"),
            ),
            ray_address=connected_address,
        )
        parent_id = tracking.open_parent(client, experiment_id, info)
        try:
            if storage_warning is not None:
                warnings.warn(storage_warning, UserWarning, stacklevel=2)
                client.set_tag(parent_id, tracking.WARNING_TAG,
                               storage_warning)
            # 4. A session whose promotion is bound to fail stops before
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

            # 5. Seeds for warm/greedy.
            mode_run, fallback_reason, seeds = self._select_seeds(
                client, parent_id
            )
            tracking.log_mode_resolution(client, parent_id, mode_run,
                                         fallback_reason)

            # 6. Tuning + trials table.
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
                enable_pruning=self.enable_pruning,
                max_iter=self.max_iter,
                grace_period=self.grace_period,
                reduction_factor=self.reduction_factor,
                max_concurrent_trials=self.max_concurrent_trials,
                resources_per_trial=self._resolved_resources,
                return_train_score=self.return_train_score,
                error_score=self.error_score,
                run_config=run_config,
            )
            provenance_by_trial = tracking.match_seed_provenance(recorder, seeds)
            tracking.tag_child_runs(
                client, parent_id, recorder,
                max_iter=self.max_iter,
                provenance_by_trial=provenance_by_trial,
            )
            rows = tracking.build_trials_rows(
                recorder,
                data_version=version,
                max_iter=self.max_iter,
                provenance_by_trial=provenance_by_trial,
            )
            tracking.log_trials_table(client, parent_id, rows)

            # 7. No completed trial means no best config: fail, whether or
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

            # 8. Refit the best completed config on all of X.
            best_pos = max(eligible, key=lambda i: rows[i].metric)
            best_row = rows[best_pos]
            best_estimator = None
            refit_config = dict(best_row.config)
            if self.refit:
                best_estimator = clone(self.estimator).set_params(**refit_config)
                refit_config.update(
                    promotion.apply_refit_seed(best_estimator, refit_seed)
                )
                if self.enable_pruning:
                    best_estimator.fit_with_length(X, y, int(best_row.best_step))
                else:
                    best_estimator.fit(X, y)

            # 9. Prepare every fitted result before completing the parent run.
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
        self._stepwise = self.enable_pruning
        self._best_training_length = (
            int(best_row.best_step) if self.enable_pruning else None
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
