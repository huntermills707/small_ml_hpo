"""Refit, test comparison, registry versions and champion alias.

Design D8 and the model-promotion spec. Promotion is an explicit step after
``fit``: ``promote(X_test, y_test)`` on a fitted search refits the current
champion's config on the data retained by ``fit``, scores both refit models
on the test data with the session's scorer, and registers the winner as a
new model version carrying the ``champion`` alias. A retained champion still
gains a new version trained on the current data. Both refits share the
session's common refit seed, and the challenger must beat the champion by
more than a configurable margin (in scorer units, greater-is-better).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filelock import FileLock
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from hpo_template import tracking
from hpo_template.devices import NONE, DriverTraining, train_on_driver
from hpo_template.seeds import OUTCOME_COMPLETED, canonical_config
from hpo_template.space import config_offender, fill_defaults

CHAMPION_ALIAS = "champion"

DECISION_FIRST = "first promotion"
DECISION_CHALLENGER = "challenger promoted"
DECISION_RETAINED = "champion retained"
DECISION_NO_BASELINE = "promoted without baseline"
DECISION_CONFLICT = "not promoted: concurrent promotion"

CONFLICT_TAG = "hpo.promotion_conflict"
PROMOTION_STATUS_TAG = "hpo.promotion_status"
# The champion version a promotion observed when it registered its version
# ("none" when there was none), written atomically with the registration.
OBSERVED_TAG = "hpo.observed_champion_version"

LEGACY_IDENTITY = "legacy-lightgbm"

CONFLICTED_SESSION_MESSAGE = (
    "this session's promotion conflicted with a concurrent promotion and "
    "its registered version is marked as conflicted; the session cannot be "
    "promoted again — re-fit the search and promote the new session instead"
)


class ConcurrentPromotionError(RuntimeError):
    """The champion changed while this session was promoting (design D8).

    Promotions of one registered model from drivers that share no local
    temporary directory are serialized by whatever schedules the sessions,
    not by the library; this error means that contract was broken. The
    champion is unchanged, the version this promotion registered is marked
    as conflicted, and the session must be re-fitted.
    """


def _fmt_version(v: int | None) -> str:
    return "none" if v is None else str(v)


def _parse_conflict(text: str | None) -> dict[str, str]:
    """``baseline=X,current=Y`` as a dict (empty for a missing tag)."""
    return dict(p.split("=", 1) for p in (text or "").split(",") if "=" in p)


def mark_conflict(client: Any, search: Any, model_name: str, version: Any,
                  baseline: str, current: str) -> None:
    """Record a lost concurrent promotion on the version and the run.

    The session is blocked before any remote write, keyed to the model the
    version belongs to (not ``search.model_name``, which may change later).
    The writes are idempotent, so a later ``promote`` call repeats exactly
    these writes and completes any that failed, without starting a new
    promotion. The conflict details go on the version first, so a copy of
    the session taken before the conflict can complete the marking with the
    detected versions; the status tag follows and marks the version as not
    promoted.
    """
    search._promotion_conflict = {
        "model_name": model_name, "version": str(version),
        "baseline": baseline, "current": current,
    }
    detail = f"baseline={baseline},current={current}"
    client.set_model_version_tag(model_name, version, CONFLICT_TAG, detail)
    client.set_model_version_tag(model_name, version, PROMOTION_STATUS_TAG,
                                 "conflict")
    client.set_model_version_tag(model_name, version, "decision",
                                 DECISION_CONFLICT)
    client.set_tag(search.parent_run_id_, CONFLICT_TAG, detail)


def promotion_lock(model_name: str, tracking_uri: str) -> FileLock:
    """Per-model lock serializing promotions across local sessions.

    Keyed to the fitted search's bound registry URI (not the process-wide
    MLflow URI, which a later fit may have repointed) and the model name.
    """
    identity = f"{tracking_uri}\0{model_name}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    path = Path(tempfile.gettempdir()) / "hpo-template-locks" / f"{digest}.lock"
    return FileLock(path)


@dataclass
class PromotionOutcome:
    decision: str
    challenger_test: float | None
    champion_test: float | None
    margin: float
    champion_version: int
    config: dict[str, Any]  # the winning config (full, resolved, seeded)
    training_length: int | None


@dataclass
class ChampionInfo:
    config: dict[str, Any]
    version: int
    estimator_identity: str


# --- estimator identity ---------------------------------------------------------

def estimator_identity(estimator: Any) -> str:
    """Canonical JSON identity: step names plus each estimator type's
    ``module:qualname``, recursing into nested pipelines.

    The module is included so a user class that shares a name with a library
    class is a different identity. Fixed constructor arguments are excluded.
    """
    def ident(est: Any) -> Any:
        if isinstance(est, Pipeline):
            return [
                [name, ident(step) if not isinstance(step, str) else step]
                for name, step in est.steps
            ]
        return f"{type(est).__module__}:{type(est).__qualname__}"

    return json.dumps(ident(estimator), separators=(",", ":"))


# --- champion lookup and runnability ---------------------------------------------

def get_champion(client: Any, model_name: str) -> ChampionInfo | None:
    """The current champion's config, read from the alias's version tags.

    Returns None only for a confirmed absence (no model, no champion alias);
    other lookup failures propagate so a transient error cannot bypass the
    baseline comparison.
    """
    from mlflow.exceptions import MlflowException

    try:
        alias = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
        version = client.get_model_version(model_name, alias.version)
    except MlflowException as exc:
        code = str(getattr(exc, "error_code", ""))
        if code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise
    config_json = version.tags.get("config")
    if config_json is None:
        # The alias points at a version we cannot reconstruct; fail loudly
        # rather than promoting without a baseline comparison.
        raise ValueError(
            f"champion version {alias.version} of '{model_name}' has no "
            "config tag; refusing to promote without a baseline"
        )
    return ChampionInfo(
        config=json.loads(config_json),
        version=alias.version,
        # Champions registered before this API carry no identity tag.
        estimator_identity=version.tags.get("estimator_identity",
                                            LEGACY_IDENTITY),
    )


def check_champion_runnable(
    champion: ChampionInfo,
    *,
    mode: str,
    estimator: Any,
    distributions: dict,
    defaults: dict[str, Any] | None,
    policy: str,
) -> tuple[bool, dict[str, Any], str | None]:
    """Mode-specific runnability of the champion's config (design D8).

    Identity equality is required in every mode. Fresh and warm check the
    config's names against the current space after ``defaults`` fills
    declared defaults (values outside current bounds stay runnable); greedy
    applies the complete config verbatim through ``set_params``. Returns
    (ok, filled_config, reason).
    """
    current_identity = estimator_identity(estimator)
    if champion.estimator_identity != current_identity:
        return False, dict(champion.config), (
            f"estimator changed (champion: {champion.estimator_identity}, "
            f"current: {current_identity})"
        )
    if mode == "greedy":
        probe = clone(estimator)
        for name, value in champion.config.items():
            try:
                probe.set_params(**{name: value})
            except ValueError as exc:
                return False, dict(champion.config), (
                    f"parameter '{name}' rejected by the estimator: {exc}"
                )
        return True, dict(champion.config), None
    filled = dict(champion.config)
    missing = []
    for name in distributions:
        if name not in filled:
            if policy == "defaults" and defaults and name in defaults:
                filled[name] = defaults[name]
            else:
                missing.append(name)
    deep_params = clone(estimator).get_params(deep=True)
    extras = [
        n for n in filled
        if n not in distributions
        # The common refit seed is applied to every deep random_state
        # parameter after config resolution, so registered configs carry it
        # even when it was never searched; it stays runnable (and is
        # overridden by the new session's own refit seed).
        and not (
            (n == "random_state" or n.endswith("__random_state"))
            and n in deep_params
        )
    ]
    if extras:
        return False, filled, (
            f"it uses hyperparameter '{extras[0]}', which the current "
            "search space no longer has"
        )
    if missing:
        return False, filled, (
            f"it lacks hyperparameter '{missing[0]}', which the current "
            "search space adds" + (
                " with no declared default" if policy == "defaults"
                else " (the 'fresh' policy fills no defaults)")
        )
    return True, filled, None


def _not_runnable_error(champion: ChampionInfo, reason: str | None) -> ValueError:
    return ValueError(
        f"champion config (version {champion.version}) is not runnable: "
        f"{reason}; pass allow_no_baseline=True to promote the challenger "
        "without a baseline comparison"
    )


def require_runnable_baseline(
    client: Any,
    model_name: str | None,
    *,
    mode: str,
    estimator: Any,
    distributions: dict,
    defaults: dict[str, Any] | None,
    policy: str,
    allow_no_baseline: bool,
) -> None:
    """Fail before any trial runs if promotion is bound to fail.

    Whether the champion's config is runnable depends only on the registry,
    the estimator and the current search space, so a session that would fail
    at the promotion step is rejected before it spends its trial budget.
    :func:`promote_search` repeats the check, since the registry may change
    while the session runs.
    """
    if model_name is None:
        return
    champion = get_champion(client, model_name)
    if champion is None or allow_no_baseline:
        return
    ok, _, reason = check_champion_runnable(
        champion, mode=mode, estimator=estimator, distributions=distributions,
        defaults=defaults, policy=policy,
    )
    if not ok:
        raise _not_runnable_error(champion, reason)


# --- refits -----------------------------------------------------------------------

def apply_refit_seed(estimator: Any, seed: int) -> dict[str, Any]:
    """Set every deep ``random_state`` parameter to the common refit seed.

    Returns the applied parameter mapping, so the resolved config recorded
    for registration includes the actual seed.
    """
    params = {
        name: seed
        for name in estimator.get_params(deep=True)
        if name == "random_state" or name.endswith("__random_state")
    }
    if params:
        estimator.set_params(**params)
    return params


def beats(challenger: float, champion: float, margin: float) -> bool:
    """Challenger wins only by more than the margin, in scorer units."""
    return challenger - champion > margin


def _train_champion(search: Any, est: Any, train: Any) -> DriverTraining:
    """Train a champion model on the driver's device (GPU design D7),
    recording a fallback from an explicit GPU setting on the parent run."""
    trained = train_on_driver(est, search._device_adapter, train,
                              "promotion refit")
    if trained.warning:
        warnings.warn(trained.warning, UserWarning, stacklevel=2)
        tracking.add_warning(search._client, search.parent_run_id_,
                             trained.warning)
    return trained


def _champion_training_length(search: Any, config: dict[str, Any]) -> int | None:
    """Training length for the champion refit (design D8).

    Only sessions that used stepwise training have one. The best step of
    this session's completed trial with the exact config is reused;
    otherwise a fresh stepwise run on the session's single split finds it.
    """
    if not search._stepwise:
        return None
    wanted = canonical_config(config)
    for row in search._rows:
        if row.outcome == OUTCOME_COMPLETED and \
                canonical_config(row.config) == wanted:
            return int(row.best_step or row.training_length)
    X, y, _, folds = search._fit_data
    (train_idx, val_idx) = folds[0]
    # The probe must train with the champion's resolved config, or the
    # length it selects would belong to a different model. Its step budget
    # is the one the session was fitted with, so a later set_params cannot
    # change it.
    probe = clone(search._promotion_snapshot["estimator"]).set_params(**config)
    trained = _train_champion(search, probe, lambda: probe.fit_steps(
        _take(X, train_idx), _take(y, train_idx),
        _take(X, val_idx), _take(y, val_idx),
        scorer=search.scorer_, max_steps=search._pruning_settings.max_iter,
        on_step=lambda *args: None,
    ))
    return int(trained.result.best_step)


def _take(data: Any, idx: Any) -> Any:
    if hasattr(data, "iloc"):
        return data.iloc[idx]
    import numpy as np

    return np.asarray(data)[idx]


def _refit_champion(
    search: Any, config: dict[str, Any]
) -> tuple[Any, int | None, str]:
    """Refit the champion's resolved config on the data retained by ``fit``;
    returns the model, its training length and the device resolved for it."""
    est = clone(search._promotion_snapshot["estimator"]).set_params(**config)
    X, y, _, _ = search._fit_data
    length = _champion_training_length(search, config)
    trained = _train_champion(
        search, est,
        lambda: (est.fit(X, y) if length is None
                 else est.fit_with_length(X, y, length)),
    )
    return est, length, trained.device


# --- the promotion step -------------------------------------------------------------

def promote_search(client: Any, search: Any, X_test: Any, y_test: Any,
                   *, test_data_version: str) -> PromotionOutcome:
    """Compare champion and challenger on test data and publish the winner.

    The caller (the fitted search's ``promote``) holds the per-model
    promotion lock, has validated that the search is fitted, names a model
    and has not been promoted before, and logs the test dataset input.
    """
    import mlflow

    snapshot = search._promotion_snapshot
    estimator = snapshot["estimator"]
    model_name = search.model_name
    margin = snapshot["promotion_margin"]
    scorer = search.scorer_

    # Versions this session registered in an earlier, failed attempt.
    from mlflow.exceptions import MlflowException

    candidates = client.search_model_versions(f"name='{model_name}'")
    pending = [
        v for v in candidates
        if v.tags.get("session_id") == search.parent_run_id_
    ]
    conflicted = [
        v for v in pending
        if v.tags.get(PROMOTION_STATUS_TAG) == "conflict"
        or CONFLICT_TAG in v.tags
    ]
    if conflicted:
        # A copy of the session from before its conflict (for example a
        # restored pickle) must not resume the conflicted version: the alias
        # would move to a version marked as not promoted. It completes the
        # marking with the versions the conflict detected (the version's
        # own record, written first; then the run's).
        lost = max(conflicted, key=lambda v: int(v.version))
        parts = _parse_conflict(lost.tags.get(CONFLICT_TAG)) or \
            _parse_conflict(client.get_run(
                search.parent_run_id_).data.tags.get(CONFLICT_TAG))
        mark_conflict(client, search, model_name, lost.version,
                      parts.get("baseline",
                                lost.tags.get(OBSERVED_TAG, "unknown")),
                      parts.get("current", "unknown"))
        raise ValueError(CONFLICTED_SESSION_MESSAGE)

    challenger_test = float(scorer(search.best_estimator_, X_test, y_test))
    if challenger_test != challenger_test:
        raise ValueError(
            "the challenger's test score is NaN; refusing to promote "
            "without a usable comparison"
        )
    champion_test: float | None = None

    champion = get_champion(client, model_name)
    # The champion observed at the start of this promotion; the re-check
    # below fails if the alias no longer matches it (design D8). int():
    # the REST store returns version numbers as strings, the SQL store
    # as integers.
    observed_version: int | None = (
        int(champion.version) if champion is not None else None
    )

    if observed_version is not None and any(
        int(v.version) == observed_version for v in pending
    ):
        # An earlier attempt moved the alias and then failed (for example a
        # timeout after the server committed). The promotion is complete;
        # repeating it would rewrite the committed version's metadata.
        raise ValueError(
            f"this session's version {observed_version} of '{model_name}' is "
            "already champion: an earlier promote call moved the alias "
            "before failing, so the promotion completed and is not repeated"
        )
    if pending:
        # The champion changed since this session registered its version:
        # either a conflict whose marking never committed (only the lost
        # in-memory session knew) or another session promoting after a
        # failed attempt. Resuming would compare against, and replace, a
        # champion the registered version was not checked against.
        latest = max(pending, key=lambda v: int(v.version))
        recorded = latest.tags.get(OBSERVED_TAG)
        if recorded is not None and recorded != _fmt_version(observed_version):
            mark_conflict(client, search, model_name, latest.version,
                          recorded, _fmt_version(observed_version))
            raise ValueError(CONFLICTED_SESSION_MESSAGE)
    # The champion this promotion compared against, recorded on the new
    # version: none for a first promotion or a promotion without baseline.
    baseline_version: int | None = None
    refit_device = NONE  # until a champion is refit
    if champion is None:
        decision = DECISION_FIRST
        winner_config = dict(search._refit_config)
        winner_estimator = search.best_estimator_
        training_length = search._best_training_length
    else:
        ok, filled, reason = check_champion_runnable(
            champion,
            mode=search.mode_run_,
            estimator=estimator,
            distributions=snapshot["param_distributions"],
            defaults=snapshot["param_defaults"],
            policy=snapshot["policy"],
        )
        if not ok:
            if not snapshot["allow_no_baseline"]:
                raise _not_runnable_error(champion, reason)
            decision = DECISION_NO_BASELINE
            winner_config = dict(search._refit_config)
            winner_estimator = search.best_estimator_
            training_length = search._best_training_length
        else:
            baseline_version = observed_version
            # The champion refit starts from the filled config; the session's
            # common refit seed is applied after config resolution, exactly
            # as for the challenger, so both use identical realized seeds.
            seeded = dict(filled)
            seeded.update({
                name: search._refit_seed
                for name in clone(estimator)
                .set_params(**filled).get_params(deep=True)
                if name == "random_state" or name.endswith("__random_state")
            })
            champion_estimator, champion_length, refit_device = \
                _refit_champion(search, seeded)
            champion_test = float(scorer(champion_estimator, X_test, y_test))
            if champion_test != champion_test:
                raise ValueError(
                    "the champion's test score is NaN; refusing to compare "
                    "or move the champion alias"
                )
            if beats(challenger_test, champion_test, margin):
                decision = DECISION_CHALLENGER
                winner_config = dict(search._refit_config)
                winner_estimator = search.best_estimator_
                training_length = search._best_training_length
            else:
                decision = DECISION_RETAINED
                winner_config = seeded
                winner_estimator = champion_estimator
                training_length = champion_length

    # Register the winner through the search's bound client (never the
    # process-wide tracking URI, which a later fit may have repointed). All
    # version metadata is written before the champion alias moves, so a
    # metadata failure leaves the previous champion selected. A retry after
    # such a failure resumes the version this session already registered
    # instead of creating another one (and conflicting on the run's
    # champion_version param).
    winner_config_json = json.dumps(winner_config, sort_keys=True, default=str)
    if pending:
        resumed = max(pending, key=lambda v: int(v.version))
        if resumed.tags.get("config") != winner_config_json:
            # The champion changed between attempts, so this retry computed
            # a different winner; reusing the pending version would tag it
            # with a config its artifact was not trained with.
            raise ValueError(
                "stale promotion attempt: the champion changed since this "
                "session's first promote call, so the winner differs from "
                "the already-registered version; re-fit the search and "
                "promote the new session instead"
            )
        version = str(resumed.version)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            # skops (the MLflow 3.x default) rejects user pipeline classes;
            # the template's estimators are user code, so serialize with
            # pickle.
            mlflow.sklearn.save_model(
                winner_estimator, tmp,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE,
            )
            client.log_artifacts(search.parent_run_id_, tmp,
                                 artifact_path="model")
        model_uri = f"runs:/{search.parent_run_id_}/model"
        try:
            client.create_registered_model(model_name)
        except MlflowException as exc:
            if str(getattr(exc, "error_code", "")) != "RESOURCE_ALREADY_EXISTS":
                raise
        registered = client.create_model_version(
            model_name, model_uri, run_id=search.parent_run_id_,
            tags={
                "session_id": search.parent_run_id_,
                "config": winner_config_json,
                OBSERVED_TAG: _fmt_version(observed_version),
            },
        )
        version = registered.version
    client.set_model_version_tag(model_name, version, "config",
                                 winner_config_json)
    client.set_model_version_tag(model_name, version, "estimator_identity",
                                 estimator_identity(estimator))
    client.set_model_version_tag(model_name, version, "scorer",
                                 search._scorer_description)
    client.set_model_version_tag(model_name, version, "data_version",
                                 search.data_version_)
    client.set_model_version_tag(model_name, version, "test_data_version",
                                 test_data_version)
    client.set_model_version_tag(model_name, version, "session_id",
                                 search.parent_run_id_)
    client.set_model_version_tag(model_name, version,
                                 "challenger_test_score",
                                 str(challenger_test))
    client.set_model_version_tag(model_name, version, "champion_test_score",
                                 str(champion_test))
    client.set_model_version_tag(model_name, version, "decision", decision)
    client.set_model_version_tag(
        model_name, version, "baseline_champion_version",
        "none" if baseline_version is None else str(baseline_version),
    )

    # Re-read the champion after registering and tagging, before recording
    # the decision on the run or moving the alias (design D8). A raw alias
    # lookup, not get_champion: a version registered by another tool (no
    # config tags) must read as a version number, not raise. A mismatch —
    # including a champion appearing where there was none — means another
    # session promoted concurrently: leave the alias alone, record no
    # decision, mark this version and the run, and fail.
    try:
        alias = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
        current_version: int | None = int(alias.version)
    except MlflowException as exc:
        code = str(getattr(exc, "error_code", ""))
        if code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            current_version = None
        else:
            raise
    if current_version != observed_version:
        fmt = _fmt_version
        mark_conflict(client, search, model_name, version,
                      fmt(observed_version), fmt(current_version))
        raise ConcurrentPromotionError(
            f"concurrent promotion: the champion of '{model_name}' changed "
            f"from version {fmt(observed_version)} to version "
            f"{fmt(current_version)} while this session was promoting; the "
            "champion is unchanged and this session registered a version "
            "marked as conflicted. Promotions of one model must be "
            "serialized by whatever schedules the sessions (see the "
            "promotion concurrency contract in the README); re-fit "
            "the search and promote the new session"
        )

    # Run params are immutable in MLflow: a retry whose values match skips
    # the write, and one whose values changed is a stale attempt (the
    # champion moved between attempts) and must not overwrite history.
    def log_param_once(key: str, value: Any) -> None:
        existing = client.get_run(search.parent_run_id_).data.params.get(key)
        text = str(value)
        if existing is None:
            client.log_param(search.parent_run_id_, key, value)
        elif existing != text:
            raise ValueError(
                f"stale promotion attempt: the run already records "
                f"'{key}={existing}' but this attempt computed '{text}'; "
                "the champion changed between attempts — re-fit the search "
                "and promote the new session instead"
            )

    log_param_once("promotion_decision", decision)
    log_param_once("challenger_test_score",
                   "null" if challenger_test is None else challenger_test)
    log_param_once("champion_test_score",
                   "null" if champion_test is None else champion_test)
    log_param_once("promotion_margin", margin)
    log_param_once("champion_version", version)
    # Not log_param_once: a retry from a driver with other hardware is not
    # stale, so the first attempt's device is kept.
    if "promotion_refit_device" not in client.get_run(
            search.parent_run_id_).data.params:
        client.log_param(search.parent_run_id_, "promotion_refit_device",
                         refit_device)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)

    return PromotionOutcome(
        decision=decision,
        challenger_test=challenger_test,
        champion_test=champion_test,
        margin=margin,
        champion_version=version,
        config=winner_config,
        training_length=training_length,
    )
