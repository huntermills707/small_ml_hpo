"""Tests for space.py (tasks 2.1-2.3, specs/search-space-compatibility)."""

import pytest

from hpo_template.space import (
    Param,
    Space,
    check_compatibility,
    compare,
    to_tune,
)


def make_space(**overrides) -> Space:
    params = [
        Param("learning_rate", "float", low=0.01, high=0.3),
        Param("num_leaves", "int", low=8, high=64),
        Param("boosting", "categorical", choices=("gbdt", "dart")),
    ]
    params = [p for p in params if p.name not in overrides.get("drop", ())]
    for p in params:
        if p.name in overrides.get("bounds", {}):
            low, high = overrides["bounds"][p.name]
            params[params.index(p)] = Param(p.name, p.kind, low=low, high=high,
                                            choices=p.choices, default=p.default)
    for p in overrides.get("add", ()):
        params.append(p)
    return Space(params)


# --- 2.1 Param validation -------------------------------------------------

def test_default_outside_bounds_rejected_with_name():
    with pytest.raises(ValueError, match="learning_rate"):
        Param("learning_rate", "float", low=0.01, high=0.3, default=0.5)


def test_nan_rejected_as_default_and_value():
    import math

    with pytest.raises(ValueError, match="learning_rate"):
        Param("learning_rate", "float", low=0.01, high=0.3, default=math.nan)
    p = Param("learning_rate", "float", low=0.01, high=0.3)
    assert p._value_offense(math.nan) is not None
    assert p._value_offense(0.1) is None


def test_default_outside_choices_rejected():
    with pytest.raises(ValueError, match="boosting"):
        Param("boosting", "categorical", choices=("gbdt", "dart"), default="xgb")


def test_default_at_bounds_accepted():
    Param("learning_rate", "float", low=0.01, high=0.3, default=0.01)
    Param("learning_rate", "float", low=0.01, high=0.3, default=0.3)


def test_invalid_kind_and_bad_bounds_rejected():
    with pytest.raises(ValueError, match="kind"):
        Param("x", "weird", low=0, high=1)
    with pytest.raises(ValueError):
        Param("x", "float", low=0.5, high=0.5)
    with pytest.raises(ValueError):
        Param("x", "logfloat", low=0, high=1)
    with pytest.raises(ValueError):
        Param("x", "categorical")


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Space([Param("a", "float", low=0, high=1), Param("a", "float", low=0, high=1)])


# --- 2.2 fingerprint / contains / to_tune ---------------------------------

def test_fingerprint_ignores_param_order():
    s1 = Space([Param("a", "float", low=0, high=1), Param("b", "int", low=1, high=4)])
    s2 = Space([Param("b", "int", low=1, high=4), Param("a", "float", low=0, high=1)])
    assert s1.fingerprint() == s2.fingerprint()


def test_fingerprint_changes_with_bound_or_default():
    base = Space([Param("a", "float", low=0, high=1, default=0.5)])
    narrowed = Space([Param("a", "float", low=0, high=0.8, default=0.5)])
    new_default = Space([Param("a", "float", low=0, high=1, default=0.4)])
    assert base.fingerprint() != narrowed.fingerprint()
    assert base.fingerprint() != new_default.fingerprint()


def test_fingerprint_round_trips_through_dicts():
    s = make_space()
    assert Space.from_dicts(s.to_dicts()).fingerprint() == s.fingerprint()


def test_membership_at_bounds_and_outside():
    s = make_space()
    assert s.config_offender({"learning_rate": 0.01, "num_leaves": 8, "boosting": "gbdt"}) is None
    assert s.config_offender({"learning_rate": 0.3, "num_leaves": 64, "boosting": "dart"}) is None
    assert s.config_offender({"learning_rate": 0.005, "num_leaves": 8, "boosting": "gbdt"}) == "learning_rate"
    assert s.config_offender({"learning_rate": 0.05, "num_leaves": 65, "boosting": "gbdt"}) == "num_leaves"
    assert s.config_offender({"learning_rate": 0.05, "num_leaves": 16, "boosting": "xgb"}) == "boosting"


def test_int_upper_bound_is_sampleable():
    s = Space([Param("num_leaves", "int", low=8, high=64)])
    domain = to_tune(s)["num_leaves"]
    # inclusive upper bound via adjusted randint: exclusive upper == high + 1
    assert domain.lower == 8
    assert domain.upper == 65
    samples = [domain.sample() for _ in range(400)]
    assert min(samples) >= 8
    assert max(samples) <= 64


def test_to_tune_kinds():
    from ray.tune.search.sample import Categorical, Float, Integer

    s = Space([
        Param("lr", "float", low=0.01, high=0.3),
        Param("lf", "logfloat", low=1e-3, high=1.0),
        Param("n", "int", low=1, high=8),
        Param("c", "categorical", choices=("a", "b")),
    ])
    spec = to_tune(s)
    assert isinstance(spec["lr"], Float)
    assert isinstance(spec["lf"], Float)
    assert isinstance(spec["n"], Integer)
    assert spec["n"].upper == 9  # adjusted so 8 remains sampleable
    assert isinstance(spec["c"], Categorical)


# --- 2.3 compare / compatibility ------------------------------------------

def test_compare_removed_added_type_changed():
    old = Space([Param("a", "int", low=1, high=4), Param("gone", "float", low=0, high=1)])
    new = Space([Param("a", "categorical", choices=("1", "2")), Param("b", "float", low=0, high=1)])
    diff = compare(old, new)
    assert diff.type_changed == ["a"]
    assert "a" in diff.removed and "gone" in diff.removed
    assert "a" in diff.added and "b" in diff.added


def test_removed_hyperparameter_forces_fresh():
    parent = make_space()
    current = make_space(add=[Param("min_child_samples", "int", low=1, high=10)])
    # current has an extra param -> that's "added"; test removed instead:
    current = Space([p for p in parent if p.name != "num_leaves"])
    r = check_compatibility(parent, current, policy="defaults")
    assert r.force_fresh
    assert "num_leaves" in r.reason


def test_type_change_forces_fresh():
    parent = make_space()
    current = make_space(bounds={})  # rebuild
    current = Space([
        Param("learning_rate", "float", low=0.01, high=0.3),
        Param("num_leaves", "categorical", choices=("8", "16", "32")),
        Param("boosting", "categorical", choices=("gbdt", "dart")),
    ])
    r = check_compatibility(parent, current, policy="defaults")
    assert r.force_fresh
    assert "num_leaves" in r.reason
    assert "type changed" in r.reason


def test_added_with_defaults_policy_fills_seeds():
    parent = make_space()
    current = make_space(add=[Param("bagging_fraction", "float", low=0.5, high=1.0, default=1.0)])
    r = check_compatibility(parent, current, policy="defaults")
    assert not r.force_fresh
    assert r.added_defaults == {"bagging_fraction": 1.0}
    seed = {"learning_rate": 0.05, "num_leaves": 16, "boosting": "gbdt"}
    filled = current.fill_defaults(seed, list(r.added_defaults))
    assert filled["bagging_fraction"] == 1.0
    assert current.config_offender(filled) is None


def test_added_without_default_forces_fresh_and_names_it():
    parent = make_space()
    current = make_space(add=[Param("bagging_fraction", "float", low=0.5, high=1.0)])
    r = check_compatibility(parent, current, policy="defaults")
    assert r.force_fresh
    assert "bagging_fraction" in r.reason
    assert "default" in r.reason


def test_added_under_fresh_policy_forces_fresh():
    parent = make_space()
    current = make_space(add=[Param("bagging_fraction", "float", low=0.5, high=1.0, default=1.0)])
    r = check_compatibility(parent, current, policy="fresh")
    assert r.force_fresh
    assert "bagging_fraction" in r.reason


def test_identical_spaces_are_compatible():
    parent = make_space()
    r = check_compatibility(parent, make_space(), policy="defaults")
    assert not r.force_fresh
    assert r.reason is None
    assert r.added_defaults == {}


def test_narrowed_range_drops_and_records_offender():
    parent = make_space()
    current = make_space(bounds={"learning_rate": (0.01, 0.1)})
    current = Space([
        Param("learning_rate", "float", low=0.01, high=0.1),
        Param("num_leaves", "int", low=8, high=64),
        Param("boosting", "categorical", choices=("gbdt", "dart")),
    ])
    assert current.config_offender({"learning_rate": 0.2, "num_leaves": 16, "boosting": "gbdt"}) == "learning_rate"
    assert current.config_offender({"learning_rate": 0.05, "num_leaves": 16, "boosting": "gbdt"}) is None
    r = check_compatibility(parent, current, policy="defaults")
    assert not r.force_fresh  # narrowing alone does not force fresh


def test_widened_range_drops_nobody():
    current = make_space()
    parent = Space([
        Param("learning_rate", "float", low=0.05, high=0.1),
        Param("num_leaves", "int", low=16, high=32),
        Param("boosting", "categorical", choices=("gbdt",)),
    ])
    cfg = {"learning_rate": 0.05, "num_leaves": 32, "boosting": "gbdt"}
    assert current.config_offender(cfg) is None


def test_compat_reason_names_parent_when_attached():
    r = check_compatibility(
        make_space(),
        Space([p for p in make_space() if p.name != "num_leaves"]),
        policy="defaults",
    ).with_parent("abc123")
    assert r.force_fresh
    assert "abc123" in r.reason


def test_unknown_policy_rejected():
    with pytest.raises(ValueError, match="policy"):
        check_compatibility(make_space(), make_space(), policy="strict")
