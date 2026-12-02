"""Tests for seeds.py (task 4.1, specs/seed-selection)."""

from datetime import datetime, timedelta

import pytest
from optuna.distributions import FloatDistribution, IntDistribution

from hpo_template.seeds import (
    SeedDroppedWarning,
    SessionMeta,
    TrialRow,
    canonical_config,
    select_seeds,
)

DISTS = {
    "learning_rate": FloatDistribution(low=0.01, high=0.3),
    "num_leaves": IntDistribution(low=8, high=64),
}

T0 = datetime(2024, 1, 1)


def meta(session_id: str, days: int = 0, direction: str = "minimize") -> SessionMeta:
    return SessionMeta(session_id=session_id, start_time=T0 + timedelta(days=days),
                       metric="rmse", direction=direction)


def row(trial_id: str, metric: float, outcome: str = "completed",
        config: dict | None = None) -> TrialRow:
    if config is None:
        # distinct config per trial so de-duplication doesn't merge ranking fixtures
        config = cfg(0.01 + 0.001 * int(trial_id.lstrip("t")))
    return TrialRow(
        trial_id=trial_id,
        config=config,
        metric=metric,
        training_length=100 if outcome == "completed" else 40,
        outcome=outcome,
        data_version="v1",
    )


def cfg(lr: float, leaves: int = 16) -> dict:
    return {"learning_rate": lr, "num_leaves": leaves}


# --- percentile ranking ----------------------------------------------------

def test_percentiles_four_candidates():
    rows = [row(f"t{i}", m) for i, m in enumerate([10.0, 20.0, 30.0, 40.0])]
    sel = select_seeds([(meta("s1"), rows)], n=4, gamma=1.0, distributions=DISTS)
    by_metric = {r.metric: c for r, c in zip(rows, sel.seeds)}
    assert by_metric[10.0].percentile == 1.0
    assert by_metric[20.0].percentile == 0.75
    assert by_metric[30.0].percentile == 0.5
    assert by_metric[40.0].percentile == 0.25


def test_single_candidate_percentile_is_one():
    sel = select_seeds([(meta("s1"), [row("t1", 5.0)])], n=1, gamma=1.0, distributions=DISTS)
    assert len(sel.seeds) == 1
    assert sel.seeds[0].percentile == 1.0


def test_ties_share_the_better_rank():
    rows = [row("t1", 10.0), row("t2", 10.0), row("t3", 30.0)]
    sel = select_seeds([(meta("s1"), rows)], n=3, gamma=1.0, distributions=DISTS)
    percentiles = sorted(c.percentile for c in sel.seeds)
    assert percentiles == [1 / 3, 1.0, 1.0]


def test_completed_only_candidates():
    rows = [
        row("t1", 10.0, outcome="pruned"),
        row("t2", 20.0, outcome="failed"),
        row("t3", 30.0),
    ]
    sel = select_seeds([(meta("s1"), rows)], n=5, gamma=1.0, distributions=DISTS)
    assert len(sel.seeds) == 1
    assert sel.seeds[0].trial_id == "t3"
    assert sel.seeds[0].percentile == 1.0


def test_maximize_direction_ranks_inversely():
    rows = [row("t1", 0.5), row("t2", 0.9)]
    sel = select_seeds([(meta("s1", direction="maximize"), rows)],
                       n=2, gamma=1.0, distributions=DISTS)
    by_trial = {c.trial_id: c for c in sel.seeds}
    assert by_trial["t2"].percentile == 1.0
    assert by_trial["t1"].percentile == 0.5


# --- age discount ----------------------------------------------------------

def test_age_discount_applied():
    older = meta("s_old", days=-10)
    newer = meta("s_new", days=0)
    sel = select_seeds(
        [(older, [row("t1", 1.0)]), (newer, [row("t2", 1.0)])],
        n=2, gamma=0.8, distributions=DISTS,
    )
    by_session = {c.session_id: c for c in sel.seeds}
    assert by_session["s_new"].age == 0
    assert by_session["s_old"].age == 1
    assert by_session["s_new"].effective_score == 1.0
    assert by_session["s_old"].effective_score == pytest.approx(0.8)


def test_parent_id_order_does_not_matter():
    sessions_a = [(meta("s1", days=-10), [row("t1", 1.0, config=cfg(0.01))]),
                  (meta("s2", days=0), [row("t2", 1.0, config=cfg(0.02))])]
    sessions_b = list(reversed(sessions_a))
    sel_a = select_seeds(sessions_a, n=2, gamma=0.8, distributions=DISTS)
    sel_b = select_seeds(sessions_b, n=2, gamma=0.8, distributions=DISTS)
    assert [(c.session_id, c.age, c.effective_score) for c in sel_a.seeds] == \
           [(c.session_id, c.age, c.effective_score) for c in sel_b.seeds]


def test_timestamp_ties_are_order_independent():
    sessions = [
        (meta("s1"), [row("t1", 1.0, config=cfg(0.01))]),
        (meta("s2"), [row("t2", 1.0, config=cfg(0.02))]),
    ]
    first = select_seeds(sessions, n=1, gamma=0.8, distributions=DISTS)
    second = select_seeds(list(reversed(sessions)), n=1, gamma=0.8, distributions=DISTS)
    assert [(c.session_id, c.age) for c in first.seeds] == [
        (c.session_id, c.age) for c in second.seeds
    ]


def test_invalid_gamma_rejected():
    sessions = [(meta("s1"), [row("t1", 1.0)])]
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            select_seeds(sessions, n=1, gamma=bad, distributions=DISTS)


# --- de-duplication --------------------------------------------------------

def test_dedup_keeps_highest_effective_score():
    cfg_a = cfg(0.05)
    sessions = [
        (meta("s1", days=-20), [row("t1", 1.0, config=cfg_a)]),   # age 1... check ages
        (meta("s2", days=0), [row("t2", 1.0, config=dict(cfg_a))]),
    ]
    # s2 is most recent (age 0): 1.0 * 0.8^0 = 1.0; s1 age 1: 0.8.
    sel = select_seeds(sessions, n=5, gamma=0.8, distributions=DISTS)
    matches = [c for c in sel.seeds if canonical_config(c.config) == canonical_config(cfg_a)]
    assert len(matches) == 1
    assert matches[0].effective_score == 1.0
    assert matches[0].session_id == "s2"


def test_dedup_keeps_0_9_scenario():
    # Spec scenario: 0.9 in one run, 0.64 in another -> merged at 0.9.
    cfg_a = cfg(0.07)
    sessions = [
        (meta("s1", days=0), [row("t1", 1.0, config=cfg_a)]),       # 1.0 * 0.9^0 = 1.0
        (meta("s2", days=-10), [row("t2", 1.0, config=dict(cfg_a))]),  # 1.0 * 0.9^1 = 0.9
    ]
    sel = select_seeds(sessions, n=5, gamma=0.9, distributions=DISTS)
    matches = [c for c in sel.seeds
               if canonical_config(c.config) == canonical_config(cfg_a)]
    assert len(matches) == 1
    assert matches[0].effective_score == pytest.approx(1.0)


# --- filtering before the cut ----------------------------------------------

def test_filtering_happens_before_the_cut():
    # 7 candidates; the 2 highest-scoring are out of space; n = 5.
    rows = [
        row("t1", 1.0, config=cfg(0.9)),   # out: lr > 0.3, but keep leaves in range
        row("t2", 2.0, config=cfg(0.5)),   # out
        row("t3", 3.0, config=cfg(0.10)),
        row("t4", 4.0, config=cfg(0.11)),
        row("t5", 5.0, config=cfg(0.12)),
        row("t6", 6.0, config=cfg(0.13)),
        row("t7", 7.0, config=cfg(0.14)),
    ]
    with pytest.warns(SeedDroppedWarning, match="learning_rate"):
        sel = select_seeds([(meta("s1"), rows)], n=5, gamma=1.0, distributions=DISTS)
    assert len(sel.seeds) == 5
    assert {c.trial_id for c in sel.seeds} == {"t3", "t4", "t5", "t6", "t7"}
    assert len(sel.drops) == 2
    assert all(d.hyperparameter == "learning_rate" for d in sel.drops)
    assert {d.trial_id for d in sel.drops} == {"t1", "t2"}


def test_no_filter_when_distributions_is_none():
    rows = [row("t1", 1.0, config=cfg(0.9)), row("t2", 2.0, config=cfg(0.05))]
    sel = select_seeds([(meta("s1"), rows)], n=2, gamma=1.0, distributions=None)
    assert len(sel.seeds) == 2
    assert sel.drops == []


def test_shortfall_recorded():
    rows = [row(f"t{i}", float(i), config=cfg(0.01 + i * 0.01)) for i in range(6)]
    sel = select_seeds([(meta("s1"), rows)], n=10, gamma=1.0, distributions=DISTS)
    assert len(sel.seeds) == 6
    assert sel.shortfall == 4


# --- ordering, provenance, defaults ----------------------------------------

def test_top_n_tie_break_younger_then_better_rank():
    sessions = [
        (meta("s_old", days=-10), [row("t_old", 1.0, config=cfg(0.20))]),
        (meta("s_young", days=0), [row("t_young", 1.0, config=cfg(0.21))]),
    ]
    # Equal percentile (1.0) and gamma=1 -> equal effective scores.
    sel = select_seeds(sessions, n=1, gamma=1.0, distributions=DISTS)
    assert len(sel.seeds) == 1
    assert sel.seeds[0].session_id == "s_young"


def test_provenance_recorded():
    sessions = [(meta("s1", days=0), [row("t9", 2.5, config=cfg(0.05))])]
    sel = select_seeds(sessions, n=1, gamma=1.0, distributions=DISTS)
    c = sel.seeds[0]
    assert c.session_id == "s1"
    assert c.trial_id == "t9"
    assert c.percentile == 1.0
    assert c.effective_score == 1.0


def test_added_defaults_filled_into_seeds():
    wider = {
        **DISTS,
        "bagging_fraction": FloatDistribution(low=0.5, high=1.0),
    }
    rows = [row("t1", 1.0, config={"learning_rate": 0.05, "num_leaves": 16})]
    sel = select_seeds(
        [(meta("s1"), rows)], n=1, gamma=1.0, distributions=wider,
        defaults_by_session={"s1": {"bagging_fraction": 1.0}},
    )
    assert sel.seeds[0].config["bagging_fraction"] == 1.0


def test_defaults_resolved_before_deduplication():
    wider = {
        **DISTS,
        "bagging_fraction": FloatDistribution(low=0.5, high=1.0),
    }
    without_default = row("t1", 1.0, config=cfg(0.05))
    with_default = row(
        "t2", 1.0, config={**cfg(0.05), "bagging_fraction": 1.0}
    )
    sessions = [
        (meta("s_old", days=-1), [without_default]),
        (meta("s_new"), [with_default]),
    ]
    sel = select_seeds(
        sessions, n=2, gamma=0.8, distributions=wider,
        defaults_by_session={"s_old": {"bagging_fraction": 1.0}},
    )
    assert len(sel.seeds) == 1
    assert sel.seeds[0].session_id == "s_new"
    assert sel.seeds[0].effective_score == 1.0
    assert sel.shortfall == 1


def test_n_must_be_positive():
    with pytest.raises(ValueError, match="n "):
        select_seeds([(meta("s1"), [row("t1", 1.0)])], n=0, gamma=1.0, distributions=DISTS)
