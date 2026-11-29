"""Search-space definition, fingerprint, compatibility check, Ray Tune conversion.

Design D2: we define our own search space (``Param``/``Space``) rather than
using Ray Tune or Optuna objects as the source of truth, because the specs need
declared defaults, fingerprints and membership checks. ``to_tune`` converts the
definition for Ray Tune; ``OptunaSearch`` accepts that format.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterator

KINDS = ("float", "logfloat", "int", "categorical")

_MISSING: Any = object()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Param:
    """One hyperparameter: name, kind, bounds or choices, optional default."""

    name: str
    kind: str
    low: float | int | None = None
    high: float | int | None = None
    choices: tuple | None = None
    default: Any = _MISSING

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(
                f"hyperparameter '{self.name}': unknown kind '{self.kind}'"
                f" (valid kinds: {', '.join(KINDS)})"
            )
        if self.kind == "categorical":
            if self.choices is None or len(self.choices) == 0:
                raise ValueError(
                    f"hyperparameter '{self.name}': categorical requires non-empty choices"
                )
            object.__setattr__(self, "choices", tuple(self.choices))
            if any(c is None for c in self.choices):
                raise ValueError(
                    f"hyperparameter '{self.name}': choices must not contain None"
                )
            if self.low is not None or self.high is not None:
                raise ValueError(
                    f"hyperparameter '{self.name}': categorical takes choices, not bounds"
                )
        else:
            if self.low is None or self.high is None:
                raise ValueError(
                    f"hyperparameter '{self.name}': {self.kind} requires low and high"
                )
            if not self.low < self.high:
                raise ValueError(
                    f"hyperparameter '{self.name}': low must be below high"
                )
            if self.kind == "logfloat" and self.low <= 0:
                raise ValueError(
                    f"hyperparameter '{self.name}': logfloat requires low > 0"
                )
            if self.kind == "int":
                if not isinstance(self.low, int) or not isinstance(self.high, int):
                    raise ValueError(
                        f"hyperparameter '{self.name}': int bounds must be integers"
                    )
            if self.choices is not None:
                raise ValueError(
                    f"hyperparameter '{self.name}': {self.kind} takes bounds, not choices"
                )
        if self.default is not _MISSING:
            if self.default is None:
                raise ValueError(
                    f"hyperparameter '{self.name}': declared default must not be None"
                )
            offender = self._value_offense(self.default)
            if offender:
                raise ValueError(
                    f"hyperparameter '{self.name}': declared default {self.default!r}"
                    f" is outside its {offender}"
                )

    def _value_offense(self, value: Any) -> str | None:
        """Return a short description of why ``value`` is out of range, or None."""
        if self.kind == "categorical":
            if value not in self.choices:
                return f"choices {list(self.choices)}"
            return None
        if isinstance(value, float) and math.isnan(value):
            return f"bounds [{self.low}, {self.high}]"
        if self.kind == "int" and not isinstance(value, int):
            return "integer range"
        try:
            if value < self.low or value > self.high:  # type: ignore[operator]
                return f"bounds [{self.low}, {self.high}]"
        except TypeError:
            return f"bounds [{self.low}, {self.high}]"
        return None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "kind": self.kind}
        if self.kind == "categorical":
            d["choices"] = list(self.choices) if self.choices is not None else []
        else:
            d["low"] = self.low
            d["high"] = self.high
        d["default"] = None if self.default is _MISSING else self.default
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Param":
        default = d.get("default", None)
        return Param(
            name=d["name"],
            kind=d["kind"],
            low=d.get("low"),
            high=d.get("high"),
            choices=tuple(d["choices"]) if d.get("choices") is not None else None,
            default=_MISSING if default is None else default,
        )


class Space:
    """An ordered collection of params; identity is order-independent."""

    def __init__(self, params: list[Param] | tuple[Param, ...]):
        names = [p.name for p in params]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate hyperparameter names: {sorted(dupes)}")
        self._params = tuple(params)

    def __iter__(self) -> Iterator[Param]:
        return iter(self._params)

    def __len__(self) -> int:
        return len(self._params)

    def __getitem__(self, name: str) -> Param:
        for p in self._params:
            if p.name == name:
                return p
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self._params]

    def to_dicts(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self._params]

    @staticmethod
    def from_dicts(dicts: list[dict[str, Any]]) -> "Space":
        return Space([Param.from_dict(d) for d in dicts])

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON (params sorted by name, keys sorted)."""
        canonical = sorted(self.to_dicts(), key=lambda d: d["name"])
        return hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()

    def check_value(self, name: str, value: Any) -> str | None:
        """Return a reason string if ``value`` is outside the param's range."""
        return self[name]._value_offense(value)

    def config_offender(
        self, config: dict[str, Any], extra_defaults: dict[str, Any] | None = None
    ) -> str | None:
        """Name of the first hyperparameter whose value falls outside the space.

        ``extra_defaults`` are values (already merged into ``config``) that exist
        only because of a declared default under the ``defaults`` policy; they
        are checked against their declared default exactly, not treated as
        out-of-space when at the default.
        """
        for name in self.names:
            if name not in config:
                if extra_defaults and name in extra_defaults:
                    continue
                return name  # missing value: caller decides if that is allowed
            reason = self.check_value(name, config[name])
            if reason is not None:
                return name
        return None

    def fill_defaults(self, config: dict[str, Any], names: list[str]) -> dict[str, Any]:
        """Return a copy of ``config`` with declared defaults filled for ``names``."""
        out = dict(config)
        for name in names:
            p = self[name]
            if p.default is _MISSING:
                raise ValueError(
                    f"hyperparameter '{name}' has no declared default to fill"
                )
            out[name] = p.default
        return out


def to_tune(space: Space) -> dict[str, Any]:
    """Convert the space to Ray Tune search-space objects (design D2).

    ``int`` uses ``tune.randint`` with the upper bound adjusted by +1 because
    Ray's ``randint`` excludes its upper bound, while our bounds are inclusive.
    """
    from ray import tune

    spec: dict[str, Any] = {}
    for p in space:
        if p.kind == "float":
            spec[p.name] = tune.uniform(p.low, p.high)  # type: ignore[arg-type]
        elif p.kind == "logfloat":
            spec[p.name] = tune.loguniform(p.low, p.high)  # type: ignore[arg-type]
        elif p.kind == "int":
            spec[p.name] = tune.randint(p.low, p.high + 1)  # type: ignore[operator]
        elif p.kind == "categorical":
            spec[p.name] = tune.choice(list(p.choices))  # type: ignore[arg-type]
    return spec


@dataclass
class SpaceDiff:
    """Difference between an old and a new space (design D2 ``compare``).

    Type-changed names are folded into both ``removed`` and ``added``.
    """

    removed: list[str]
    added: list[str]
    type_changed: list[str]


def compare(old: Space, new: Space) -> SpaceDiff:
    old_names = set(old.names)
    new_names = set(new.names)
    type_changed = sorted(
        n for n in old_names & new_names if old[n].kind != new[n].kind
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


def check_compatibility(parent: Space, current: Space, policy: str) -> CompatResult:
    """Check one parent space against the current space (spec: search-space-compatibility).

    - removed or type-changed hyperparameters force a fresh start;
    - added hyperparameters follow ``policy``: ``fresh`` forces a fresh start,
      ``defaults`` fills declared defaults into seeds (forcing fresh if any
      added hyperparameter lacks a default).
    """
    if policy not in ("fresh", "defaults"):
        raise ValueError(f"unknown compatibility policy '{policy}' (use fresh or defaults)")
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
            p = current[name]
            if p.default is _MISSING:
                return CompatResult(
                    force_fresh=True,
                    reason=f"added hyperparameter '{name}' has no declared default",
                )
            defaults[name] = p.default
        return CompatResult(force_fresh=False, added_defaults=defaults)
    return CompatResult(force_fresh=False)
