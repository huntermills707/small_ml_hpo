"""Tests for space.py (task 1.1, specs/search-space-compatibility)."""

import pytest
from lightgbm import LGBMRegressor
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hpo_template.space import (
    check_compatibility,
    compare,
    config_offender,
    fill_defaults,
    fingerprint,
    legacy_space_to_distributions,
    parse_space_definition,
    serialize_distributions,
    validate_distributions,
)


def make_estimator() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LGBMRegressor(n_estimators=10, verbosity=-1)),
    ])


def make_dists(**overrides):
    dists = {
        "model__learning_rate": FloatDistribution(low=0.01, high=0.3),
        "model__num_leaves": IntDistribution(low=8, high=64),
        "model__boosting_type": CategoricalDistribution(choices=("gbdt", "dart")),
    }
    dists.update(overrides)
    return dists


GOOD_CONFIG = {
    "model__learning_rate": 0.05,
    "model__num_leaves": 16,
    "model__boosting_type": "gbdt",
}


# --- validation (fresh/warm) ------------------------------------------------

def test_default_outside_bounds_rejected_with_name():
    with pytest.raises(ValueError, match="model__learning_rate"):
        validate_distributions(
            make_estimator(), make_dists(), {"model__learning_rate": 0.5},
            mode="fresh",
        )


def test_unknown_name_rejected_with_name():
    dists = make_dists(**{"model__no_such_param": FloatDistribution(0, 1)})
    with pytest.raises(ValueError, match="model__no_such_param"):
        validate_distributions(make_estimator(), dists, None, mode="warm")


def test_default_at_bounds_accepted():
    validate_distributions(
        make_estimator(), make_dists(),
        {"model__learning_rate": 0.01, "model__num_leaves": 64},
        mode="fresh",
    )


def test_nan_default_rejected():
    with pytest.raises(ValueError, match="model__learning_rate"):
        validate_distributions(
            make_estimator(), make_dists(),
            {"model__learning_rate": float("nan")}, mode="warm",
        )


def test_default_for_unknown_name_rejected():
    with pytest.raises(ValueError, match="model__missing"):
        validate_distributions(
            make_estimator(), make_dists(), {"model__missing": 1.0},
            mode="fresh",
        )


def test_greedy_accepts_unknown_names_and_bad_defaults():
    """Greedy skips semantic validation: unknown names and out-of-distribution
    defaults are fine as long as the definitions serialize."""
    dists = make_dists(**{"totally_unknown": FloatDistribution(0, 1)})
    validate_distributions(
        make_estimator(), dists, {"model__learning_rate": 99.0, "totally_unknown": 0.5},
        mode="greedy",
    )


# --- fingerprint ------------------------------------------------------------

def test_fingerprint_ignores_mapping_order():
    a = make_dists()
    b = dict(reversed(list(a.items())))
    assert fingerprint(a, {"model__learning_rate": 0.05}) == \
        fingerprint(b, {"model__learning_rate": 0.05})


def test_fingerprint_changes_with_bound_log_or_step():
    base = make_dists()
    changed_bound = make_dists(
        **{"model__learning_rate": FloatDistribution(low=0.01, high=0.1)}
    )
    changed_log = make_dists(
        **{"model__learning_rate": FloatDistribution(low=0.01, high=0.3, log=True)}
    )
    changed_step = make_dists(
        **{"model__num_leaves": IntDistribution(low=8, high=64, step=2)}
    )
    assert fingerprint(base) != fingerprint(changed_bound)
    assert fingerprint(base) != fingerprint(changed_log)
    assert fingerprint(base) != fingerprint(changed_step)


def test_fingerprint_changes_with_defaults():
    base = make_dists()
    assert fingerprint(base, {"model__learning_rate": 0.05}) != \
        fingerprint(base, {"model__learning_rate": 0.06})
    assert fingerprint(base) != fingerprint(base, {"model__learning_rate": 0.05})


def test_serialization_round_trips_through_parse():
    dists = make_dists()
    parsed = parse_space_definition(
        serialize_distributions(dists, {"model__learning_rate": 0.05})
    )
    assert fingerprint(parsed) == fingerprint(dists)


# --- membership -------------------------------------------------------------

def test_config_offender_at_bounds_and_outside():
    dists = make_dists()
    assert config_offender(dists, GOOD_CONFIG) is None
    assert config_offender(dists, {**GOOD_CONFIG, "model__learning_rate": 0.005}) == \
        "model__learning_rate"
    assert config_offender(dists, {**GOOD_CONFIG, "model__num_leaves": 65}) == \
        "model__num_leaves"
    assert config_offender(dists, {**GOOD_CONFIG, "model__boosting_type": "xgb"}) == \
        "model__boosting_type"
    missing = {k: v for k, v in GOOD_CONFIG.items() if k != "model__num_leaves"}
    assert config_offender(dists, missing) == "model__num_leaves"


# --- compare / compatibility -------------------------------------------------

def test_compare_removed_added_type_changed():
    old = {
        "a": IntDistribution(low=1, high=4),
        "gone": FloatDistribution(low=0, high=1),
    }
    new = {
        "a": CategoricalDistribution(choices=(1, 2)),
        "b": FloatDistribution(low=0, high=1),
    }
    diff = compare(old, new)
    assert diff.type_changed == ["a"]
    assert "a" in diff.removed and "gone" in diff.removed
    assert "a" in diff.added and "b" in diff.added


def test_compare_log_and_step_changes_are_type_changes():
    old = {"a": FloatDistribution(low=0.01, high=1.0)}
    new = {"a": FloatDistribution(low=0.01, high=1.0, log=True)}
    diff = compare(old, new)
    assert diff.type_changed == ["a"]
    old_step = {"a": IntDistribution(low=1, high=8)}
    new_step = {"a": IntDistribution(low=1, high=8, step=2)}
    assert compare(old_step, new_step).type_changed == ["a"]


def test_removed_hyperparameter_forces_fresh():
    parent = make_dists()
    current = {k: v for k, v in parent.items() if k != "model__num_leaves"}
    r = check_compatibility(parent, current, None, policy="defaults")
    assert r.force_fresh
    assert "model__num_leaves" in r.reason


def test_added_with_defaults_policy_fills_seeds():
    parent = make_dists()
    current = make_dists(
        **{"model__bagging_fraction": FloatDistribution(low=0.5, high=1.0)}
    )
    r = check_compatibility(
        parent, current, {"model__bagging_fraction": 1.0}, policy="defaults"
    )
    assert not r.force_fresh
    assert r.added_defaults == {"model__bagging_fraction": 1.0}
    filled = fill_defaults(GOOD_CONFIG, list(r.added_defaults), r.added_defaults)
    assert filled["model__bagging_fraction"] == 1.0
    assert config_offender(current, filled) is None


def test_added_without_default_forces_fresh_and_names_it():
    parent = make_dists()
    current = make_dists(
        **{"model__bagging_fraction": FloatDistribution(low=0.5, high=1.0)}
    )
    r = check_compatibility(parent, current, None, policy="defaults")
    assert r.force_fresh
    assert "model__bagging_fraction" in r.reason
    assert "default" in r.reason


def test_added_under_fresh_policy_forces_fresh():
    parent = make_dists()
    current = make_dists(
        **{"model__bagging_fraction": FloatDistribution(low=0.5, high=1.0)}
    )
    r = check_compatibility(
        parent, current, {"model__bagging_fraction": 1.0}, policy="fresh"
    )
    assert r.force_fresh
    assert "model__bagging_fraction" in r.reason


def test_identical_spaces_are_compatible():
    r = check_compatibility(make_dists(), make_dists(), None, policy="defaults")
    assert not r.force_fresh
    assert r.reason is None
    assert r.added_defaults == {}


def test_narrowed_range_drops_and_records_offender():
    current = make_dists(
        **{"model__learning_rate": FloatDistribution(low=0.01, high=0.1)}
    )
    assert config_offender(current, {**GOOD_CONFIG, "model__learning_rate": 0.2}) == \
        "model__learning_rate"
    assert config_offender(current, GOOD_CONFIG) is None
    r = check_compatibility(make_dists(), current, None, policy="defaults")
    assert not r.force_fresh  # narrowing alone does not force fresh


def test_compat_reason_names_parent_when_attached():
    current = {k: v for k, v in make_dists().items() if k != "model__num_leaves"}
    r = check_compatibility(make_dists(), current, None,
                            policy="defaults").with_parent("abc123")
    assert r.force_fresh
    assert "abc123" in r.reason


def test_unknown_policy_rejected():
    with pytest.raises(ValueError, match="policy"):
        check_compatibility(make_dists(), make_dists(), None, policy="strict")


# --- legacy conversion --------------------------------------------------------

def test_legacy_param_dicts_convert():
    legacy = [
        {"name": "learning_rate", "kind": "logfloat", "low": 0.01, "high": 0.3,
         "default": 0.05},
        {"name": "num_leaves", "kind": "int", "low": 8, "high": 64, "default": None},
        {"name": "boosting", "kind": "categorical", "choices": ["gbdt", "dart"],
         "default": None},
        {"name": "subsample", "kind": "float", "low": 0.5, "high": 1.0,
         "default": None},
    ]
    dists = legacy_space_to_distributions(legacy)
    assert isinstance(dists["learning_rate"], FloatDistribution)
    assert dists["learning_rate"].log
    assert isinstance(dists["num_leaves"], IntDistribution)
    assert isinstance(dists["boosting"], CategoricalDistribution)
    assert not dists["subsample"].log


def test_parse_space_definition_reads_legacy_list():
    legacy = [{"name": "learning_rate", "kind": "float", "low": 0.01, "high": 0.3,
               "default": None}]
    import json

    dists = parse_space_definition(json.dumps(legacy))
    assert isinstance(dists["learning_rate"], FloatDistribution)


def test_legacy_names_do_not_match_pipeline_names():
    """Old parents searched bare names; against a pipeline space every name is
    removed and added, so warm sessions fall back to fresh."""
    legacy = legacy_space_to_distributions(
        [{"name": "learning_rate", "kind": "float", "low": 0.01, "high": 0.3,
          "default": None}]
    )
    r = check_compatibility(legacy, make_dists(), None, policy="defaults")
    assert r.force_fresh
    assert "learning_rate" in r.reason


def test_step_grid_membership_checked():
    dists = {"model__num_leaves": IntDistribution(low=1, high=9, step=2)}
    assert config_offender(dists, {"model__num_leaves": 3}) is None
    # 2 is inside the bounds but not on the step grid [1, 3, 5, 7, 9]
    assert config_offender(dists, {"model__num_leaves": 2}) == "model__num_leaves"
    with pytest.raises(ValueError, match="model__num_leaves"):
        validate_distributions(
            make_estimator(), dists, {"model__num_leaves": 2}, mode="warm",
        )
