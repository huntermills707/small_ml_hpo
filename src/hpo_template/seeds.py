"""Percentile ranking, gamma discount, de-duplication, top-n seed selection.

Design D10 and the seed-selection spec. Candidates come only from the
user-named parent sessions, are ranked *within* each session (so scores
from different data versions are never compared directly), discounted by
age, de-duplicated, filtered against the current search space, and cut to
the top ``n``.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from optuna.distributions import BaseDistribution

from hpo_template.space import config_offender

OUTCOME_COMPLETED = "completed"
OUTCOME_PRUNED = "pruned"
OUTCOME_FAILED = "failed"


class SeedDroppedWarning(UserWarning):
    """A candidate seed was dropped by the current-space check (warm mode)."""


@dataclass
class TrialRow:
    """One row of a session's trials table (also `trials.jsonl` schema)."""

    trial_id: str
    config: dict[str, Any]
    metric: float | None
    training_length: int | None
    outcome: str
    data_version: str | None = None
    provenance: dict[str, Any] | None = None
    # Best validation step for completed stepwise trials (design D8); None
    # otherwise.
    best_step: int | None = None
    # The Ray trial ID, so a row can be matched to its child run.
    ray_trial_id: str | None = None


@dataclass
class SessionMeta:
    """What seed selection needs to know about a parent session."""

    session_id: str
    start_time: datetime
    metric: str
    direction: str  # "minimize" | "maximize"

    def __post_init__(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(
                f"session {self.session_id}: direction must be minimize or maximize"
            )


@dataclass
class Candidate:
    """A config eligible to become a seed, with its provenance."""

    config: dict[str, Any]
    percentile: float
    effective_score: float
    session_id: str
    trial_id: str
    rank: int
    age: int


@dataclass
class SeedDrop:
    """A candidate dropped by the search-space filter, with the cause."""

    session_id: str
    trial_id: str
    config: dict[str, Any]
    hyperparameter: str


@dataclass
class SeedSelection:
    """Outcome of seed selection."""

    seeds: list[Candidate]
    shortfall: int = 0
    drops: list[SeedDrop] = field(default_factory=list)


def canonical_config(config: dict[str, Any]) -> str:
    """Canonical JSON of a config (keys sorted; Python floats round-trip)."""
    return json.dumps(config, sort_keys=True)


def _validate(gamma: float, n: int) -> None:
    if not (0.0 < gamma <= 1.0):
        raise ValueError(
            f"gamma must be in the valid range (0, 1], got {gamma}"
        )
    if n < 1:
        raise ValueError(f"n (seed count) must be at least 1, got {n}")


def _ranks(rows: list[TrialRow], direction: str) -> list[int]:
    """Rank 1 is best; tied metrics share the better rank."""
    def better(a: float, b: float) -> bool:
        return a < b if direction == "minimize" else a > b

    ranks = []
    for row in rows:
        rank = 1 + sum(
            1
            for other in rows
            if other is not row and better(other.metric, row.metric)  # type: ignore[operator]
        )
        ranks.append(rank)
    return ranks


def _ages(sessions: list[tuple[SessionMeta, list[TrialRow]]]) -> dict[str, int]:
    """Age by start time among the named sessions: 0 = most recent."""
    ordered = sorted(
        sessions,
        key=lambda s: (s[0].start_time, s[0].session_id),
        reverse=True,
    )
    return {meta.session_id: i for i, (meta, _) in enumerate(ordered)}


def select_seeds(
    sessions: list[tuple[SessionMeta, list[TrialRow]]],
    n: int,
    gamma: float,
    distributions: dict[str, BaseDistribution] | None,
    defaults_by_session: dict[str, dict[str, Any]] | None = None,
) -> SeedSelection:
    """Select the top-``n`` seed configs (design D10 order of operations).

    ``distributions=None`` bypasses the search-space filter (greedy sessions
    retrain the selected configs verbatim, so nothing is filtered here).
    Each filtered-out candidate is recorded as a drop and reported as a
    :class:`SeedDroppedWarning`.
    """
    _validate(gamma, n)
    ages = _ages(sessions)
    defaults_by_session = defaults_by_session or {}

    # 1. eligible trials: completed only; 2. within-run percentile.
    candidates: list[Candidate] = []
    for meta, rows in sessions:
        eligible = [r for r in rows if r.outcome == OUTCOME_COMPLETED]
        if not eligible:
            continue
        ranks = _ranks(eligible, meta.direction)
        count = len(eligible)
        for row, rank in zip(eligible, ranks):
            percentile = (count - rank + 1) / count
            candidates.append(
                Candidate(
                    config=dict(row.config),
                    percentile=percentile,
                    effective_score=percentile,  # discounted below
                    session_id=meta.session_id,
                    trial_id=row.trial_id,
                    rank=rank,
                    age=ages[meta.session_id],
                )
            )

    # 3. age discount.
    for c in candidates:
        c.effective_score = c.percentile * (gamma ** c.age)

    # 4. merge defaults, then de-duplicate by the resulting canonical config.
    best: dict[str, Candidate] = {}
    order: list[str] = []
    for c in candidates:
        config = dict(c.config)
        for name, value in defaults_by_session.get(c.session_id, {}).items():
            config.setdefault(name, value)
        c.config = config
        key = canonical_config(config)
        if key not in best:
            best[key] = c
            order.append(key)
        else:
            cur = best[key]
            if (c.effective_score, -c.age, -c.rank) > (
                cur.effective_score,
                -cur.age,
                -cur.rank,
            ):
                best[key] = c

    # 5. search-space filter (before the cut), recording each drop and
    # warning the user (spec: out-of-space seeds are dropped, warm mode).
    drops: list[SeedDrop] = []
    kept: list[Candidate] = []
    for key in order:
        c = best[key]
        offender = (
            None if distributions is None
            else config_offender(distributions, c.config)
        )
        if offender is not None:
            drops.append(
                SeedDrop(
                    session_id=c.session_id,
                    trial_id=c.trial_id,
                    config=c.config,
                    hyperparameter=offender,
                )
            )
            warnings.warn(
                f"seed from parent session {c.session_id} "
                f"(trial {c.trial_id}) dropped: hyperparameter '{offender}' "
                "is outside the current search space",
                SeedDroppedWarning,
                stacklevel=2,
            )
            continue
        kept.append(c)

    # 6. top-n cut: effective score, then younger session, then better rank.
    kept.sort(key=lambda c: (-c.effective_score, c.age, c.rank))
    seeds = kept[:n]
    shortfall = max(0, n - len(seeds))
    return SeedSelection(seeds=seeds, shortfall=shortfall, drops=drops)
