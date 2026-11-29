"""Tests for SessionSettings validation (task 5.3, specs/hpo-modes)."""

from types import SimpleNamespace

import pytest

from hpo_template.config import SessionSettings, UserConfig


def test_unknown_mode_lists_valid_modes():
    with pytest.raises(ValueError) as exc:
        SessionSettings(mode="hot").validate()
    msg = str(exc.value)
    assert "hot" in msg
    for mode in ("fresh", "warm", "greedy"):
        assert mode in msg


def test_warm_budget_below_n_plus_m():
    with pytest.raises(ValueError, match=r"at least n \+ m \(15\)"):
        SessionSettings(mode="warm", n=5, m=10, budget=12,
                        parents=["s1"]).validate()


def test_warm_without_parents_rejected():
    with pytest.raises(ValueError, match="parent runs are required"):
        SessionSettings(mode="warm", n=2, m=2, budget=8).validate()


def test_greedy_without_parents_rejected():
    with pytest.raises(ValueError, match="parent runs are required"):
        SessionSettings(mode="greedy", n=2).validate()


def test_fresh_budget_below_m_rejected():
    with pytest.raises(ValueError, match="at least m \\(4\\)"):
        SessionSettings(mode="fresh", m=4, budget=3).validate()


def test_greedy_ignores_m_and_budget():
    settings = SessionSettings(mode="greedy", n=2, m=0, budget=0, parents=["s1"])
    settings.validate()  # must not raise


def test_invalid_gamma_rejected_early():
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        SessionSettings(mode="fresh", m=1, budget=2, gamma=1.5).validate()


def test_negative_counts_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        SessionSettings(mode="fresh", m=-1, budget=0).validate()
    with pytest.raises(ValueError, match="non-negative"):
        SessionSettings(mode="warm", n=2, m=1, budget=-1, parents=["s1"]).validate()


def test_unknown_policy_rejected():
    with pytest.raises(ValueError, match="policy"):
        SessionSettings(mode="fresh", m=1, budget=2, policy="strict").validate()


def test_valid_settings_pass():
    SessionSettings(mode="warm", n=2, m=3, budget=8, parents=["s1"],
                    gamma=0.8).validate()
    SessionSettings(mode="fresh", m=8, budget=30).validate()


def test_negative_promotion_margin_rejected(tiny_user_config):
    values = {**vars(tiny_user_config), "promotion_margin": -0.1}
    with pytest.raises(ValueError, match="promotion_margin"):
        UserConfig.from_module(SimpleNamespace(**values))


def test_promotion_margin_defaults_to_zero(tiny_user_config):
    values = vars(tiny_user_config).copy()
    del values["promotion_margin"]
    assert UserConfig.from_module(SimpleNamespace(**values)).promotion_margin == 0.0
