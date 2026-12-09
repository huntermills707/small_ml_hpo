"""Tests for promotion.py (task 5.2, specs/model-promotion)."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template import promotion, tracking
from hpo_template.stepwise import StepwisePipeline
from tests.test_search import (
    DISTS,
    make_clf_data,
    make_data,
    make_estimator,
    make_holdout_search,
    make_search,
    parent_runs,
)

MODEL = "test_champion"


def search_kw(tmp_path, **kw):
    kw.setdefault("model_name", MODEL)
    # one trial: these tests are about the registry, not the search
    kw.setdefault("n_trials", 1)
    return kw


def test_beats_margin_maximize():
    # Spec numbers: negated RMSE, margin 0.5.
    assert promotion.beats(-41.0, -42.0, 0.5)
    assert not promotion.beats(-41.8, -42.0, 0.5)
    assert promotion.beats(0.9, 0.8, 0.05)
    assert not promotion.beats(0.83, 0.8, 0.05)


def test_estimator_identity_structure():
    est = make_estimator()
    identity = json.loads(promotion.estimator_identity(est))
    assert identity[0][0] == "scale"
    assert identity[1] == ["model", "lightgbm.sklearn:LGBMRegressor"]
    # fixed constructor arguments are excluded
    other = make_estimator(n_estimators=999)
    assert promotion.estimator_identity(other) == promotion.estimator_identity(est)


def test_same_named_class_from_another_module_is_a_different_identity():
    class LGBMRegressor:  # same name, different module
        pass

    mine = Pipeline([("model", LGBMRegressor())])
    theirs = Pipeline([("model", __import__("lightgbm").LGBMRegressor())])
    assert promotion.estimator_identity(mine) != \
        promotion.estimator_identity(theirs)


@pytest.mark.usefixtures("in_process_tuning")
def test_fit_without_promote_leaves_registry_unchanged(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    assert s._client.search_model_versions(f"name='{MODEL}'") == []


@pytest.mark.usefixtures("in_process_tuning")
def test_promote_without_model_name_fails(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path).fit(X, y)  # no model_name
    with pytest.raises(ValueError, match="model name"):
        s.promote(X, y)


@pytest.mark.slow
def test_first_promotion(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    outcome = s.promote(X, y)
    assert outcome.decision == promotion.DECISION_FIRST
    assert outcome.champion_version == 1
    assert outcome.challenger_test is not None
    assert outcome.champion_test is None

    client = s._client
    alias = client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 1
    tags = client.get_model_version(MODEL, 1).tags
    config = json.loads(tags["config"])
    # the registered config is the actual resolved config, including the seed
    seed = int(client.get_run(s.parent_run_id_).data.params["refit_random_state"])
    assert config["model__random_state"] == seed
    assert tags["estimator_identity"] == promotion.estimator_identity(s.estimator)
    assert tags["data_version"] == s.data_version_
    assert tags["test_data_version"]
    assert tags["session_id"] == s.parent_run_id_
    assert tags["decision"] == promotion.DECISION_FIRST
    assert client.get_run(s.parent_run_id_).data.params["champion_version"] == "1"


@pytest.mark.slow
def test_challenger_promoted_then_config_read_back(tmp_path):
    X, y = make_data()
    # A deterministically weak first session: the searched learning rate is
    # so small that 15 rounds barely move from the mean. The champion's
    # config stays runnable later (out-of-bounds values are allowed).
    weak = make_search(
        tmp_path, **search_kw(tmp_path),
        param_distributions={
            "model__learning_rate": FloatDistribution(1e-6, 1e-5, log=True),
            "model__num_leaves": IntDistribution(2, 4),
            "model__reg_alpha": DISTS["model__reg_alpha"],
        },
    ).fit(X, y)
    weak.promote(X, y)

    strong = make_search(tmp_path,
                         **search_kw(tmp_path, n_trials=4)).fit(X, y)
    outcome = strong.promote(X, y)
    assert outcome.decision == promotion.DECISION_CHALLENGER
    assert outcome.champion_version == 2
    assert outcome.challenger_test > outcome.champion_test

    champion = promotion.get_champion(strong._client, MODEL)
    assert champion.config == outcome.config


@pytest.mark.slow
def test_champion_retained_within_margin_still_gains_version(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path),
                     promotion_margin=1e9).fit(X, y)
    outcome = s2.promote(X, y)
    assert outcome.decision == promotion.DECISION_RETAINED
    assert outcome.champion_version == 2
    alias = s2._client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 2  # new version, refit on the current data
    tags = s2._client.get_model_version(MODEL, 2).tags
    assert tags["decision"] == promotion.DECISION_RETAINED
    # the retained config is the champion's, not the challenger's
    assert json.loads(tags["config"])["model__random_state"] is not None


@pytest.mark.usefixtures("in_process_tuning")
def test_second_promote_fails_without_changing_registry(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s.promote(X, y)
    with pytest.raises(ValueError, match="already promoted"):
        s.promote(X, y)
    versions = s._client.search_model_versions(f"name='{MODEL}'")
    assert len(versions) == 1


@pytest.mark.slow
def test_different_estimator_not_runnable_unless_allowed(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)

    rf = Pipeline([("model", RandomForestRegressor(n_estimators=5,
                                                   random_state=0))])
    s2 = make_search(
        tmp_path, **search_kw(tmp_path),
        estimator=rf,
        param_distributions={"model__max_depth": IntDistribution(2, 8)},
    )
    with pytest.raises(ValueError, match="estimator changed"):
        s2.fit(X, y)
    failed = [r for r in parent_runs(s2) if r.info.status == "FAILED"]
    assert len(failed) == 1

    s3 = make_search(
        tmp_path, **search_kw(tmp_path), allow_no_baseline=True,
        estimator=rf,
        param_distributions={"model__max_depth": IntDistribution(2, 8)},
    ).fit(X, y)
    outcome = s3.promote(X, y)
    assert outcome.decision == promotion.DECISION_NO_BASELINE
    assert outcome.champion_version == 2


@pytest.mark.slow
def test_greedy_champion_with_space_removed_param_compared_verbatim(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    champion_config = promotion.get_champion(s1._client, MODEL).config
    assert "model__reg_alpha" in champion_config

    # The current space no longer has reg_alpha, but the estimator still
    # accepts it: greedy runnability is verbatim through set_params.
    narrow = {k: v for k, v in DISTS.items() if k != "model__reg_alpha"}
    s2 = make_search(
        tmp_path, **search_kw(tmp_path), mode="greedy",
        parents=[s1.parent_run_id_], param_distributions=narrow, n_seeds=1,
    ).fit(X, y)
    outcome = s2.promote(X, y)
    assert outcome.decision in (promotion.DECISION_CHALLENGER,
                                promotion.DECISION_RETAINED)
    assert outcome.champion_test is not None


@pytest.mark.slow
def test_none_and_searched_random_states_align_on_common_seed(tmp_path):
    X, y = make_data()
    # Champion from a session whose estimator had random_state=None.
    s1 = make_search(
        tmp_path, **search_kw(tmp_path),
        estimator=make_estimator(random_state=None), random_state=3,
    ).fit(X, y)
    s1.promote(X, y)
    seed1 = int(s1._client.get_run(s1.parent_run_id_)
                .data.params["refit_random_state"])
    champ_config = promotion.get_champion(s1._client, MODEL).config
    assert champ_config["model__random_state"] == seed1

    # Challenger from a session that searches random_state.
    dists = dict(DISTS)
    dists["model__random_state"] = IntDistribution(0, 100)
    s2 = make_search(tmp_path, **search_kw(tmp_path),
                     param_distributions=dists, random_state=9).fit(X, y)
    outcome = s2.promote(X, y)
    seed2 = int(s2._client.get_run(s2.parent_run_id_)
                .data.params["refit_random_state"])
    # Both refits realized the session's common seed, whatever the configs had.
    assert s2._refit_config["model__random_state"] == seed2
    tags = s2._client.get_model_version(MODEL, outcome.champion_version).tags
    registered = json.loads(tags["config"])
    assert registered["model__random_state"] == seed2


@pytest.mark.slow
def test_failed_promote_keeps_parent_finished_and_usable(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    # Champion becomes unrunnable between fit and promote.
    rf = Pipeline([("model", RandomForestRegressor(n_estimators=5,
                                                   random_state=0))])
    s2 = make_search(
        tmp_path, **search_kw(tmp_path),
        estimator=rf,
        param_distributions={"model__max_depth": IntDistribution(2, 8)},
        allow_no_baseline=False,
    )
    # Bypass the fit-time check by fitting without a model name, then
    # promoting as if it had one.
    s2.model_name = None
    s2.fit(X, y)
    s2.model_name = MODEL
    with pytest.raises(ValueError, match="not runnable"):
        s2.promote(X, y)
    run = s2._client.get_run(s2.parent_run_id_)
    assert run.info.status == "FINISHED"
    assert tracking.PROMOTION_ERROR_TAG in run.data.tags
    loaded = tracking.load_parent_session(s2._client, s2.parent_run_id_)
    assert loaded.rows


@pytest.mark.usefixtures("in_process_tuning")
def test_promote_refits_champion_on_the_fit_data(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    # promote takes only the test data; the champion is refit on the data
    # retained by fit.
    outcome = s2.promote(X, y)
    assert outcome.champion_test is not None


@pytest.mark.slow
def test_registered_classifier_predicts_string_labels(tmp_path):
    import mlflow

    X, y = make_clf_data()
    clf = StepwisePipeline([
        ("scale", StandardScaler()),
        ("model", LGBMClassifier(n_estimators=15, n_jobs=1,
                                 min_child_samples=1, verbosity=-1)),
    ])
    s = make_search(tmp_path, **search_kw(tmp_path), estimator=clf,
                    scoring="neg_log_loss").fit(X, y)
    s.promote(X, y)
    mlflow.set_tracking_uri(s._tracking_uri)
    loaded = mlflow.sklearn.load_model(f"models:/{MODEL}@champion")
    predictions = loaded.predict(X)
    assert set(predictions) <= {"no", "yes"}


@pytest.mark.usefixtures("in_process_tuning")
@pytest.mark.usefixtures("in_process_tuning")
def test_champion_without_config_tag_fails_loudly(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s.promote(X, y)
    client = s._client
    source = client.get_model_version(MODEL, 1).source
    untagged = client.create_model_version(MODEL, source=source)
    client.set_registered_model_alias(MODEL, "champion", untagged.version)
    with pytest.raises(ValueError, match="config tag"):
        promotion.get_champion(client, MODEL)


def test_get_champion_propagates_unexpected_errors():
    class FlakyClient:
        def get_model_version_by_alias(self, *a, **k):
            raise RuntimeError("registry unavailable")

    with pytest.raises(RuntimeError, match="registry unavailable"):
        promotion.get_champion(FlakyClient(), MODEL)


@pytest.mark.slow
def test_overlapping_promotions_are_serialized(tmp_path):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    real_get_champion = promotion.get_champion
    guard = threading.Lock()
    active = 0
    max_active = 0

    def slow_get_champion(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.1)
            return real_get_champion(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    original = promotion.get_champion
    promotion.get_champion = slow_get_champion
    barrier = threading.Barrier(2)

    def promote(s):
        barrier.wait()
        return s.promote(X, y)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(promote, [s1, s2]))
    finally:
        promotion.get_champion = original

    assert max_active == 1
    assert sum(o.decision == promotion.DECISION_FIRST for o in outcomes) == 1
    versions = s1._client.search_model_versions(f"name='{MODEL}'")
    assert len(versions) == 2


@pytest.mark.usefixtures("in_process_tuning")
def test_promote_rejects_mutated_fit_data(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    y.iloc[0] = y.iloc[0] + 1000.0  # in-place mutation of the retained target
    with pytest.raises(ValueError, match="modified after fitting"):
        s.promote(X, y)
    assert s._client.search_model_versions(f"name='{MODEL}'") == []


@pytest.mark.usefixtures("in_process_tuning")
def test_nan_challenger_score_blocks_promotion(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s.scorer_ = lambda est, X_, y_: float("nan")
    with pytest.raises(ValueError, match="NaN"):
        s.promote(X, y)
    assert s._client.search_model_versions(f"name='{MODEL}'") == []


@pytest.mark.usefixtures("in_process_tuning")
def test_promotion_uses_fitted_estimator_snapshot(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    fitted_identity = promotion.estimator_identity(s.estimator)
    # Changing the constructor parameter after fit must not desynchronize
    # the registry from the fitted session.
    s.set_params(estimator=Pipeline([("model", RandomForestRegressor(
        n_estimators=2, random_state=0))]))
    outcome = s.promote(X, y)
    tags = s._client.get_model_version(MODEL, outcome.champion_version).tags
    assert tags["estimator_identity"] == fitted_identity


@pytest.mark.usefixtures("in_process_tuning")
def test_pending_version_lookup_failure_prevents_new_registration(
    tmp_path, monkeypatch
):
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    search = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    created = []

    def fail_lookup(*args, **kwargs):
        raise MlflowException("registry unavailable")

    monkeypatch.setattr(search._client, "search_model_versions", fail_lookup)
    monkeypatch.setattr(
        search._client, "create_model_version",
        lambda *args, **kwargs: created.append(args),
    )
    with pytest.raises(MlflowException, match="registry unavailable"):
        search.promote(X, y)
    assert not created


@pytest.mark.usefixtures("in_process_tuning")
def test_retry_resumes_pending_version_before_config_tag_write(
    tmp_path, monkeypatch
):
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    search = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    real_set_tag = search._client.set_model_version_tag
    failed = False

    def fail_first_config_tag(*args, **kwargs):
        nonlocal failed
        if args[2] == "config" and not failed:
            failed = True
            raise MlflowException("tag write failed")
        return real_set_tag(*args, **kwargs)

    monkeypatch.setattr(
        search._client, "set_model_version_tag", fail_first_config_tag
    )
    with pytest.raises(MlflowException, match="tag write failed"):
        search.promote(X, y)

    outcome = search.promote(X, y)
    assert str(outcome.champion_version) == "1"
    versions = search._client.search_model_versions(f"name='{MODEL}'")
    assert len(versions) == 1
    assert json.loads(versions[0].tags["config"]) == outcome.config


# --- concurrent promotions (external-platform-targets 3.1-3.4) -------------------

def race_alias_move(search, monkeypatch, action):
    """Run ``action(direct_client)`` at the point between the promotion's
    comparison and its champion re-check (the version-tag writes)."""
    real = search._client.set_model_version_tag
    fired = []

    def wrapper(*args, **kwargs):
        result = real(*args, **kwargs)
        if len(args) >= 3 and args[2] == "decision" and not fired:
            fired.append(True)
            action(tracking.make_client(search._tracking_uri))
        return result

    monkeypatch.setattr(search._client, "set_model_version_tag", wrapper)


@pytest.mark.slow
def test_baseline_champion_version_recorded_across_promotions(tmp_path):
    X, y = make_data()
    # v1: first promotion of a deterministically weak champion
    weak = make_search(
        tmp_path, **search_kw(tmp_path),
        param_distributions={
            "model__learning_rate": FloatDistribution(1e-6, 1e-5, log=True),
            "model__num_leaves": IntDistribution(2, 4),
            "model__reg_alpha": DISTS["model__reg_alpha"],
        },
    ).fit(X, y)
    assert weak.promote(X, y).decision == promotion.DECISION_FIRST
    # v2: challenger promoted
    strong = make_search(tmp_path,
                         **search_kw(tmp_path, n_trials=4)).fit(X, y)
    assert strong.promote(X, y).decision == promotion.DECISION_CHALLENGER
    # v3: champion retained
    s3 = make_search(tmp_path, **search_kw(tmp_path),
                     promotion_margin=1e9).fit(X, y)
    assert s3.promote(X, y).decision == promotion.DECISION_RETAINED

    client = s3._client
    assert client.get_model_version(
        MODEL, 1).tags["baseline_champion_version"] == "none"
    assert client.get_model_version(
        MODEL, 2).tags["baseline_champion_version"] == "1"
    assert client.get_model_version(
        MODEL, 3).tags["baseline_champion_version"] == "2"


@pytest.mark.slow
def test_concurrent_champion_change_fails_loudly(tmp_path, monkeypatch):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)  # v1 champion
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def move_alias(client):
        # another session registers and champions v3 mid-promotion
        source = client.get_model_version(MODEL, 1).source
        racer = client.create_model_version(MODEL, source=source)
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(s2, monkeypatch, move_alias)
    with pytest.raises(promotion.ConcurrentPromotionError, match=MODEL):
        s2.promote(X, y)

    client = s2._client
    alias = client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 3  # the racer's version stays champion
    # s2's version (2) stays registered but is marked conflicted
    tags = client.get_model_version(MODEL, 2).tags
    assert tags["decision"] == promotion.DECISION_CONFLICT
    assert tags[promotion.PROMOTION_STATUS_TAG] == "conflict"
    run = client.get_run(s2.parent_run_id_)
    assert promotion.CONFLICT_TAG in run.data.tags
    assert "1" in run.data.tags[promotion.CONFLICT_TAG]  # the baseline
    assert "3" in run.data.tags[promotion.CONFLICT_TAG]  # the new champion
    # no decision was recorded on the run
    assert "promotion_decision" not in run.data.params
    assert "champion_version" not in run.data.params


@pytest.mark.usefixtures("in_process_tuning")
def test_first_promotion_race_fails_loudly(tmp_path, monkeypatch):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def register_first_champion(client):
        racer = client.create_model_version(
            MODEL, source=f"runs:/{s1.parent_run_id_}/model")
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(s1, monkeypatch, register_first_champion)
    with pytest.raises(promotion.ConcurrentPromotionError, match=MODEL):
        s1.promote(X, y)
    client = s1._client
    alias = client.get_model_version_by_alias(MODEL, "champion")
    assert alias.version == 2  # the racer's version stays champion
    # s1's own version (1) is the one marked conflicted
    tags = client.get_model_version(MODEL, 1).tags
    assert tags["decision"] == promotion.DECISION_CONFLICT
    assert tags[promotion.PROMOTION_STATUS_TAG] == "conflict"


@pytest.mark.usefixtures("in_process_tuning")
def test_foreign_champion_during_promotion_is_a_conflict(tmp_path, monkeypatch):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def move_to_foreign(client):
        # a version without any of this system's tags
        source = client.get_model_version(MODEL, 1).source
        foreign = client.create_model_version(MODEL, source=source)
        client.set_registered_model_alias(MODEL, "champion", foreign.version)

    race_alias_move(s2, monkeypatch, move_to_foreign)
    # the concurrent-promotion error, not the missing-config-tag error
    with pytest.raises(promotion.ConcurrentPromotionError, match=MODEL):
        s2.promote(X, y)


@pytest.mark.usefixtures("in_process_tuning")
def test_no_contention_records_no_conflict(tmp_path):
    X, y = make_data()
    s = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    outcome = s.promote(X, y)
    client = s._client
    run = client.get_run(s.parent_run_id_)
    assert promotion.CONFLICT_TAG not in run.data.tags
    tags = client.get_model_version(
        MODEL, outcome.champion_version).tags
    assert promotion.PROMOTION_STATUS_TAG not in tags
    assert run.data.params["promotion_decision"] == outcome.decision


@pytest.mark.usefixtures("in_process_tuning")
def test_promote_after_conflict_fails_without_registry_change(
    tmp_path, monkeypatch
):
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def move_alias(client):
        source = client.get_model_version(MODEL, 1).source
        racer = client.create_model_version(MODEL, source=source)
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(s2, monkeypatch, move_alias)
    with pytest.raises(promotion.ConcurrentPromotionError):
        s2.promote(X, y)

    client = s2._client
    versions_before = {
        (v.version, tuple(sorted(v.tags.items())))
        for v in client.search_model_versions(f"name='{MODEL}'")
    }
    alias_before = client.get_model_version_by_alias(MODEL, "champion").version
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    versions_after = {
        (v.version, tuple(sorted(v.tags.items())))
        for v in client.search_model_versions(f"name='{MODEL}'")
    }
    assert versions_after == versions_before
    assert client.get_model_version_by_alias(
        MODEL, "champion").version == alias_before


@pytest.mark.usefixtures("in_process_tuning")
def test_failed_conflict_write_is_completed_by_the_next_promote(
    tmp_path, monkeypatch
):
    """A conflict whose marking writes fail stays blocked, and the next
    promote call completes only the conflict marking."""
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def move_alias(client):
        source = client.get_model_version(MODEL, 1).source
        racer = client.create_model_version(MODEL, source=source)
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(s2, monkeypatch, move_alias)
    raced = s2._client.set_model_version_tag

    def fail_status(*args, **kwargs):
        if args[2] == promotion.PROMOTION_STATUS_TAG:
            raise MlflowException("tag write failed")
        return raced(*args, **kwargs)

    monkeypatch.setattr(s2._client, "set_model_version_tag", fail_status)
    with pytest.raises(MlflowException, match="tag write failed"):
        s2.promote(X, y)
    client = s2._client
    assert promotion.PROMOTION_STATUS_TAG not in client.get_model_version(
        MODEL, 2).tags

    monkeypatch.setattr(s2._client, "set_model_version_tag", raced)
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    tags = client.get_model_version(MODEL, 2).tags
    assert tags[promotion.PROMOTION_STATUS_TAG] == "conflict"
    assert tags["decision"] == promotion.DECISION_CONFLICT
    run = client.get_run(s2.parent_run_id_)
    assert run.data.tags[promotion.CONFLICT_TAG] == "baseline=1,current=3"
    assert client.get_model_version_by_alias(MODEL, "champion").version == 3
    assert len(client.search_model_versions(f"name='{MODEL}'")) == 3


@pytest.mark.usefixtures("in_process_tuning")
def test_restored_pre_conflict_session_cannot_resume_conflicted_version(
    tmp_path, monkeypatch
):
    """A copy of the session taken before its conflict must not move the
    alias to the version the conflict marked."""
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    def move_alias(client):
        source = client.get_model_version(MODEL, 1).source
        racer = client.create_model_version(MODEL, source=source)
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(s2, monkeypatch, move_alias)
    with pytest.raises(promotion.ConcurrentPromotionError):
        s2.promote(X, y)
    monkeypatch.undo()

    # the state a pickle taken before the conflict would restore
    s2._promotion_conflict = False
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    client = s2._client
    assert client.get_model_version_by_alias(MODEL, "champion").version == 3
    assert client.get_model_version(MODEL, 2).tags[
        promotion.PROMOTION_STATUS_TAG] == "conflict"


def _race_to_runnable_champion(search, monkeypatch):
    """Mid-promotion, another session champions v3: a runnable copy of v1
    (same config tags), so a resumed comparison reaches the same winner."""
    def move_alias(client):
        v1 = client.get_model_version(MODEL, 1)
        racer = client.create_model_version(MODEL, source=v1.source,
                                            tags=dict(v1.tags))
        client.set_registered_model_alias(MODEL, "champion", racer.version)

    race_alias_move(search, monkeypatch, move_alias)


@pytest.mark.usefixtures("in_process_tuning")
def test_restored_session_rejected_when_conflict_marking_never_committed(
    tmp_path, monkeypatch
):
    """The first conflict write fails, so only the lost in-memory session
    knew of the conflict: a pre-conflict copy must still not move the alias
    from the concurrent champion to this session's version."""
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    _race_to_runnable_champion(s2, monkeypatch)
    raced = s2._client.set_model_version_tag

    def fail_conflict_writes(*args, **kwargs):
        if args[2] in (promotion.CONFLICT_TAG,
                       promotion.PROMOTION_STATUS_TAG):
            raise MlflowException("tag write failed")
        return raced(*args, **kwargs)

    monkeypatch.setattr(s2._client, "set_model_version_tag",
                        fail_conflict_writes)
    with pytest.raises(MlflowException, match="tag write failed"):
        s2.promote(X, y)
    monkeypatch.undo()
    client = s2._client
    assert promotion.CONFLICT_TAG not in client.get_model_version(
        MODEL, 2).tags

    s2._promotion_conflict = False  # a copy taken before the conflict
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    assert client.get_model_version_by_alias(MODEL, "champion").version == 3
    tags = client.get_model_version(MODEL, 2).tags
    assert tags[promotion.PROMOTION_STATUS_TAG] == "conflict"
    assert tags[promotion.CONFLICT_TAG] == "baseline=1,current=3"


@pytest.mark.usefixtures("in_process_tuning")
def test_restored_session_recovers_detected_conflict_versions(
    tmp_path, monkeypatch
):
    """The run-tag write fails; a pre-conflict copy completes it with the
    versions the conflict detected, not placeholders."""
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    _race_to_runnable_champion(s2, monkeypatch)
    real_set_tag = s2._client.set_tag

    def fail_run_conflict_tag(run_id, key, *args, **kwargs):
        if key == promotion.CONFLICT_TAG:
            raise MlflowException("run tag write failed")
        return real_set_tag(run_id, key, *args, **kwargs)

    monkeypatch.setattr(s2._client, "set_tag", fail_run_conflict_tag)
    with pytest.raises(MlflowException, match="run tag write failed"):
        s2.promote(X, y)
    monkeypatch.undo()
    client = s2._client
    assert promotion.CONFLICT_TAG not in client.get_run(
        s2.parent_run_id_).data.tags

    s2._promotion_conflict = False  # a copy taken before the conflict
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    run = client.get_run(s2.parent_run_id_)
    assert run.data.tags[promotion.CONFLICT_TAG] == "baseline=1,current=3"


@pytest.mark.usefixtures("in_process_tuning")
def test_conflict_replay_stays_on_the_conflicted_model(tmp_path, monkeypatch):
    """Changing model_name after a conflict must not mark another model's
    version; the replay targets the model the conflict happened on."""
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    _race_to_runnable_champion(s2, monkeypatch)
    with pytest.raises(promotion.ConcurrentPromotionError):
        s2.promote(X, y)
    monkeypatch.undo()

    s2.model_name = "another_model"
    with pytest.raises(ValueError, match="re-fit"):
        s2.promote(X, y)
    client = s2._client
    assert client.search_model_versions("name='another_model'") == []
    assert client.get_model_version(MODEL, 2).tags[
        promotion.PROMOTION_STATUS_TAG] == "conflict"


@pytest.mark.usefixtures("in_process_tuning")
def test_retry_after_committed_alias_does_not_rewrite_metadata(
    tmp_path, monkeypatch
):
    """The alias move committed but the call failed (e.g. a proxy timeout):
    a retry must not rewrite the committed version's metadata."""
    from mlflow.exceptions import MlflowException

    X, y = make_data()
    search = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    real = search._client.set_registered_model_alias

    def commit_then_fail(*args, **kwargs):
        real(*args, **kwargs)
        raise MlflowException("504 gateway timeout")

    monkeypatch.setattr(search._client, "set_registered_model_alias",
                        commit_then_fail)
    with pytest.raises(MlflowException, match="504"):
        search.promote(X, y)
    monkeypatch.undo()
    client = search._client
    before = client.get_model_version(MODEL, 1).tags

    with pytest.raises(ValueError, match="already champion"):
        search.promote(X, y)
    assert client.get_model_version(MODEL, 1).tags == before
    assert before["baseline_champion_version"] == "none"
    assert before["decision"] == promotion.DECISION_FIRST


@pytest.mark.usefixtures("in_process_tuning")
def test_string_version_numbers_from_rest_store_are_not_a_conflict(
    tmp_path, monkeypatch
):
    """The REST store returns version numbers as strings; the champion
    re-check must not read that as a concurrent change."""
    X, y = make_data()
    s1 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_search(tmp_path, **search_kw(tmp_path)).fit(X, y)

    real_get_champion = promotion.get_champion

    def string_version_champion(client, model_name):
        champ = real_get_champion(client, model_name)
        if champ is None:
            return None
        return promotion.ChampionInfo(
            config=champ.config, version=str(champ.version),
            estimator_identity=champ.estimator_identity,
        )

    monkeypatch.setattr(promotion, "get_champion", string_version_champion)
    outcome = s2.promote(X, y)
    assert outcome.decision in (promotion.DECISION_CHALLENGER,
                                promotion.DECISION_RETAINED)
    run = s2._client.get_run(s2.parent_run_id_)
    assert promotion.CONFLICT_TAG not in run.data.tags


# --- champion training length from the fitted pruning settings ---------------------

@pytest.mark.usefixtures("in_process_tuning")
def test_champion_probe_uses_the_fitted_step_budget(tmp_path, monkeypatch):
    """A champion config untried in this session runs a stepwise probe; the
    probe's budget is the one recorded at fit, so a set_params(max_iter=...)
    after fit cannot change it."""
    X, y = make_data()
    s1 = make_holdout_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_holdout_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s2.set_params(max_iter=3)  # after fit: must not affect the probe
    budgets = []
    original = StepwisePipeline.fit_steps

    def spy(self, *args, **kwargs):
        budgets.append(kwargs.get("max_steps"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StepwisePipeline, "fit_steps", spy)
    outcome = s2.promote(X, y)
    assert budgets == [15]  # the fitted budget, not the set_params value
    assert outcome.champion_test is not None


@pytest.mark.usefixtures("in_process_tuning")
def test_champion_tried_in_the_session_reuses_its_best_step(
    tmp_path, monkeypatch
):
    """A champion config the session already tried reuses that trial's best
    step; no probe runs."""
    X, y = make_data()
    s1 = make_holdout_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    s1.promote(X, y)
    s2 = make_holdout_search(tmp_path, **search_kw(tmp_path)).fit(X, y)
    # Make the session's trial config equal the seeded champion config, so
    # the tried-config branch is taken (registered configs carry the common
    # refit seed; the in-process fake trial's config does not).
    s2._rows[0].config = {
        **s2._rows[0].config, "model__random_state": s2._refit_seed,
    }

    def no_probe(self, *args, **kwargs):
        raise AssertionError("the probe must not run for a tried config")

    monkeypatch.setattr(StepwisePipeline, "fit_steps", no_probe)
    outcome = s2.promote(X, y)
    # identical configs and seeds tie, so the champion is retained: this
    # decision is only reachable through the champion-refit branch
    assert outcome.decision == promotion.DECISION_RETAINED
    assert outcome.champion_test is not None
    assert outcome.training_length == 7  # the fake trial's best step
