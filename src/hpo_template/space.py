"""Search space over Optuna distributions: validation, fingerprint, compatibility.

Design D5: the search space is a mapping of nested estimator parameter names
(``step__param``) to Optuna distributions, with optional defaults declared
separately in ``param_defaults``. Ray's ``OptunaSearch`` takes the mapping
directly, so there is no conversion layer.

- Fresh and warm sessions validate names against the estimator's deep
  parameters and defaults against their distributions during ``fit``.
- Greedy sessions skip that semantic validation; the definitions are only
  serialized for provenance.
- The fingerprint is a SHA-256 of the canonical JSON of the serialized
  distributions plus defaults, so it is independent of mapping order.
- Compatibility compares distribution kinds: a change of class, ``log`` or
  ``step`` counts as both removed and added.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
    distribution_to_json,
    json_to_distribution,
)
from sklearn.base import clone

MODES = ("fresh", "warm", "greedy")
POLICIES = ("fresh", "defaults")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def distribution_kind(d: BaseDistribution) -> tuple:
    """Identity of a distribution for compatibility: class, log and step."""
    return (
        type(d).__name__,
        bool(getattr(d, "log", False)),
        getattr(d, "step", None),
    )


def _contains(d: BaseDistribution, value: Any) -> bool:
    """Whether ``value`` lies inside the distribution.

    Checks the step grid as well as the bounds: a value between the bounds
    that is not on the grid (e.g. 2 for ``IntDistribution(1, 9, step=2)``)
    cannot be sampled and counts as outside.
    """
    if isinstance(d, CategoricalDistribution):
        return value in d.choices
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    if isinstance(d, IntDistribution) and not float(value).is_integer():
        return False
    if not d.low <= value <= d.high:
        return False
    step = getattr(d, "step", None)
    if step:
        ratio = (value - d.low) / step
        if abs(ratio - round(ratio)) > 1e-9:
            return False
    return True


def serialize_distributions(
    param_distributions: dict[str, BaseDistribution],
    param_defaults: dict[str, Any] | None = None,
) -> str:
    """Canonical JSON of the space, for fingerprints and provenance tags."""
    payload = {
        "distributions": {
            name: json.loads(distribution_to_json(d))
            for name, d in param_distributions.items()
        },
        "defaults": dict(param_defaults or {}),
    }
    return _canonical_json(payload)


def parse_space_definition(definition_json: str) -> dict[str, BaseDistribution]:
    """Read a recorded ``space_definition`` tag back into distributions.

    Parent sessions recorded before this API stored a list of ``Param``
    dicts; those are converted (their bare names usually will not match
    pipeline names, so warm sessions naming them fall back to fresh).
    """
    obj = json.loads(definition_json)
    if isinstance(obj, list):
        return legacy_space_to_distributions(obj)
    return {
        name: json_to_distribution(json.dumps(d))
        for name, d in obj.get("distributions", {}).items()
    }


def legacy_space_to_distributions(dicts: list[dict[str, Any]]) -> dict[str, BaseDistribution]:
    """Convert old ``Param`` dicts (name/kind/low/high/choices) to distributions."""
    out: dict[str, BaseDistribution] = {}
    for d in dicts:
        kind = d["kind"]
        if kind == "float":
            out[d["name"]] = FloatDistribution(low=d["low"], high=d["high"])
        elif kind == "logfloat":
            out[d["name"]] = FloatDistribution(low=d["low"], high=d["high"], log=True)
        elif kind == "int":
            out[d["name"]] = IntDistribution(low=d["low"], high=d["high"])
        elif kind == "categorical":
            out[d["name"]] = CategoricalDistribution(choices=list(d["choices"]))
        else:
            raise ValueError(f"unknown legacy param kind '{kind}'")
    return out


def validate_distributions(
    estimator: Any,
    param_distributions: dict[str, BaseDistribution],
    param_defaults: dict[str, Any] | None,
    mode: str,
) -> None:
    """Fit-time space validation (design D5).

    Fresh and warm: every name must be a deep parameter of the estimator and
    every declared default must lie inside its distribution. Greedy: the
    definitions only need to serialize for provenance.
    """
    if mode == "greedy":
        serialize_distributions(param_distributions, param_defaults)
        return
    valid_names = set(clone(estimator).get_params(deep=True))
    for name in param_distributions:
        if name not in valid_names:
            raise ValueError(
                f"unknown hyperparameter name '{name}': not a parameter of the "
                "estimator (use nested names like 'step__param')"
            )
    for name, default in (param_defaults or {}).items():
        d = param_distributions.get(name)
        if d is None:
            raise ValueError(
                f"declared default for '{name}', which is not in the search space"
            )
        if not _contains(d, default):
            raise ValueError(
                f"hyperparameter '{name}': declared default {default!r} is "
                "outside its distribution"
            )


def fingerprint(
    param_distributions: dict[str, BaseDistribution],
    param_defaults: dict[str, Any] | None = None,
) -> str:
    """SHA-256 of the canonical space JSON; independent of mapping order."""
    return hashlib.sha256(
        serialize_distributions(param_distributions, param_defaults).encode("utf-8")
    ).hexdigest()


def config_offender(
    distributions: dict[str, BaseDistribution], config: dict[str, Any]
) -> str | None:
    """Name of the first hyperparameter whose value falls outside the space."""
    for name, d in distributions.items():
        if name not in config:
            return name
        if not _contains(d, config[name]):
            return name
    return None


def fill_defaults(
    config: dict[str, Any],
    names: list[str],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Return a copy of ``config`` with declared defaults filled for ``names``."""
    out = dict(config)
    for name in names:
        if name not in defaults:
            raise ValueError(
                f"hyperparameter '{name}' has no declared default to fill"
            )
        out[name] = defaults[name]
    return out


@dataclass
class SpaceDiff:
    """Difference between an old and a new space (design D5 ``compare``).

    Type-changed names (class, ``log`` or ``step`` changed) are folded into
    both ``removed`` and ``added``.
    """

    removed: list[str]
    added: list[str]
    type_changed: list[str]


def compare(
    old: dict[str, BaseDistribution], new: dict[str, BaseDistribution]
) -> SpaceDiff:
    old_names = set(old)
    new_names = set(new)
    type_changed = sorted(
        n for n in old_names & new_names
        if distribution_kind(old[n]) != distribution_kind(new[n])
    )
    removed = sorted((old_names - new_names) | set(type_changed))
    added = sorted((new_names - old_names) | set(type_changed))
    return SpaceDiff(removed=removed, added=added, type_changed=type_changed)


@dataclass
class CompatResult:
    """Compatibility of one parent session's space with the current space."""

    force_fresh: bool
    reason: str | None = None
    added_defaults: dict[str, Any] = field(default_factory=dict)

    def with_parent(self, parent_id: str) -> "CompatResult":
        """Attach the parent session ID to the reason (session-level record)."""
        if self.reason is None:
            return self
        return CompatResult(
            force_fresh=self.force_fresh,
            reason=f"parent session {parent_id}: {self.reason}",
            added_defaults=dict(self.added_defaults),
        )


def check_compatibility(
    parent: dict[str, BaseDistribution],
    current: dict[str, BaseDistribution],
    current_defaults: dict[str, Any] | None,
    policy: str,
) -> CompatResult:
    """Check one parent space against the current space.

    - removed or type-changed hyperparameters force a fresh start;
    - added hyperparameters follow ``policy``: ``fresh`` forces a fresh start,
      ``defaults`` fills declared defaults into seeds (forcing fresh if any
      added hyperparameter lacks a default).
    """
    if policy not in POLICIES:
        raise ValueError(
            f"unknown compatibility policy '{policy}' (use fresh or defaults)"
        )
    current_defaults = current_defaults or {}
    diff = compare(parent, current)
    if diff.type_changed:
        names = ", ".join(diff.type_changed)
        return CompatResult(
            force_fresh=True,
            reason=f"type changed for hyperparameter(s): {names}",
        )
    if diff.removed:
        names = ", ".join(diff.removed)
        return CompatResult(
            force_fresh=True,
            reason=f"removed hyperparameter(s): {names}",
        )
    if diff.added:
        if policy == "fresh":
            names = ", ".join(diff.added)
            return CompatResult(
                force_fresh=True,
                reason=f"added hyperparameter(s) under fresh policy: {names}",
            )
        defaults: dict[str, Any] = {}
        for name in diff.added:
            if name not in current_defaults:
                return CompatResult(
                    force_fresh=True,
                    reason=f"added hyperparameter '{name}' has no declared default",
                )
            defaults[name] = current_defaults[name]
        return CompatResult(force_fresh=False, added_defaults=defaults)
    return CompatResult(force_fresh=False)
