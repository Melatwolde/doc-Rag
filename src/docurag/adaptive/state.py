"""Persistence and configuration for the adaptive retrieval learner.

The learner state is stored as JSON so that experiments can be inspected and
reproduced. Writes use a temporary file followed by ``os.replace`` so an
interrupted write cannot corrupt an existing valid state.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import CorruptedStateError, InvalidRewardError, StateError, StateVersionError

STATE_VERSION = 1
DEFAULT_STATE_PATH = Path("artifacts/bandit_state.json")


@dataclass(frozen=True)
class RewardConfig:
    """Reward bounds and optional normalization into the UCB range ``[0, 1]``.

    Rewards outside ``[minimum, maximum]`` are rejected rather than clipped.
    When ``normalize`` is true, accepted rewards are linearly mapped to
    ``[0, 1]`` before they are used by UCB1. When it is false, the configured
    bounds must already lie inside ``[0, 1]``.
    """

    minimum: float = 0.0
    maximum: float = 1.0
    normalize: bool = False

    def __post_init__(self) -> None:
        minimum = float(self.minimum)
        maximum = float(self.maximum)
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError("reward bounds must be finite")
        if maximum <= minimum:
            raise ValueError("maximum reward bound must be greater than minimum")
        if not self.normalize and (minimum < 0.0 or maximum > 1.0):
            raise ValueError(
                "reward bounds must lie within [0, 1] when normalization is disabled"
            )
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "normalize", bool(self.normalize))

    def normalize_reward(self, reward: float) -> float:
        """Validate a reward and return its normalized value for UCB1."""
        try:
            value = float(reward)
        except (TypeError, ValueError) as exc:
            raise InvalidRewardError("reward must be a finite number") from exc
        if not math.isfinite(value):
            raise InvalidRewardError("reward must be finite")
        if value < self.minimum or value > self.maximum:
            raise InvalidRewardError(
                f"reward {value!r} is outside the configured bounds "
                f"[{self.minimum}, {self.maximum}]"
            )
        if self.normalize:
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value


@dataclass
class LearnerState:
    """Serializable snapshot of a UCB learner."""

    actions: list[int]
    counts: dict[int, int]
    cumulative_rewards: dict[int, float]
    average_rewards: dict[int, float]
    cumulative_raw_rewards: dict[int, float]
    total_decisions: int
    seed: int | None
    exploration_weight: float
    reward_bounds: tuple[float, float]
    normalize_rewards: bool
    exploration_order: list[int]
    pending_counts: dict[int, int] = field(default_factory=dict)
    version: int = STATE_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the state."""
        return {
            "version": self.version,
            "actions": list(self.actions),
            "counts": {str(action): self.counts[action] for action in self.actions},
            "cumulative_rewards": {
                str(action): self.cumulative_rewards[action] for action in self.actions
            },
            "average_rewards": {
                str(action): self.average_rewards[action] for action in self.actions
            },
            "cumulative_raw_rewards": {
                str(action): self.cumulative_raw_rewards[action] for action in self.actions
            },
            "total_decisions": self.total_decisions,
            "seed": self.seed,
            "exploration_weight": self.exploration_weight,
            "reward_bounds": [self.reward_bounds[0], self.reward_bounds[1]],
            "normalize_rewards": self.normalize_rewards,
            "exploration_order": list(self.exploration_order),
            "pending_counts": {
                str(action): self.pending_counts.get(action, 0)
                for action in self.actions
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LearnerState":
        """Validate and construct state from a decoded JSON object."""
        if not isinstance(payload, Mapping):
            raise CorruptedStateError("state must be a JSON object")

        version = payload.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise CorruptedStateError("state version must be an integer")
        if version != STATE_VERSION:
            raise StateVersionError(
                f"unsupported state version {version}; expected {STATE_VERSION}"
            )

        required_fields = (
            "actions",
            "counts",
            "cumulative_rewards",
            "average_rewards",
            "cumulative_raw_rewards",
            "total_decisions",
            "seed",
            "exploration_weight",
            "reward_bounds",
            "normalize_rewards",
            "exploration_order",
        )
        missing = [field for field in required_fields if field not in payload]
        if missing:
            raise CorruptedStateError(f"state is missing required fields: {', '.join(missing)}")

        actions_raw = payload["actions"]
        if not isinstance(actions_raw, list) or not actions_raw:
            raise CorruptedStateError("actions must be a non-empty list")
        actions = [_validated_action(value) for value in actions_raw]
        if len(set(actions)) != len(actions):
            raise CorruptedStateError("actions must be unique")

        counts = _parse_int_mapping(payload["counts"], actions, "counts")
        cumulative_rewards = _parse_float_mapping(
            payload["cumulative_rewards"], actions, "cumulative_rewards"
        )
        average_rewards = _parse_float_mapping(
            payload["average_rewards"], actions, "average_rewards"
        )
        cumulative_raw_rewards = _parse_float_mapping(
            payload["cumulative_raw_rewards"], actions, "cumulative_raw_rewards"
        )

        for action in actions:
            count = counts[action]
            cumulative = cumulative_rewards[action]
            if count < 0:
                raise CorruptedStateError("counts must be non-negative")
            if cumulative < -1e-9 or cumulative > count + 1e-9:
                raise CorruptedStateError(
                    f"cumulative reward for action {action} is inconsistent with its count"
                )
            expected_average = cumulative / count if count else 0.0
            average = average_rewards[action]
            if average < -1e-9 or average > 1.0 + 1e-9:
                raise CorruptedStateError(
                    f"average reward for action {action} must lie within [0, 1]"
                )
            if not math.isclose(average, expected_average, rel_tol=1e-9, abs_tol=1e-9):
                raise CorruptedStateError(
                    f"average reward for action {action} does not match cumulative statistics"
                )

        pending_raw = payload.get("pending_counts")
        if pending_raw is None:
            pending_counts = {action: 0 for action in actions}
        else:
            pending_counts = _parse_int_mapping(
                pending_raw, actions, "pending_counts"
            )
        for action in actions:
            if pending_counts[action] < 0 or pending_counts[action] > counts[action]:
                raise CorruptedStateError(
                    f"pending count for action {action} is inconsistent with its count"
                )

        total_decisions = payload["total_decisions"]
        if isinstance(total_decisions, bool) or not isinstance(total_decisions, int):
            raise CorruptedStateError("total_decisions must be an integer")
        if total_decisions < 0 or total_decisions != sum(counts.values()):
            raise CorruptedStateError("total_decisions does not match action counts")

        seed = payload["seed"]
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise CorruptedStateError("seed must be an integer or null")

        exploration_weight = _finite_float(
            payload["exploration_weight"], "exploration_weight"
        )
        if exploration_weight < 0.0:
            raise CorruptedStateError("exploration_weight must be non-negative")

        bounds = payload["reward_bounds"]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise CorruptedStateError("reward_bounds must contain exactly two values")
        normalize_rewards = payload["normalize_rewards"]
        if not isinstance(normalize_rewards, bool):
            raise CorruptedStateError("normalize_rewards must be a boolean")
        try:
            reward_config = RewardConfig(
                minimum=_finite_float(bounds[0], "reward_bounds[0]"),
                maximum=_finite_float(bounds[1], "reward_bounds[1]"),
                normalize=normalize_rewards,
            )
        except ValueError as exc:
            raise CorruptedStateError(f"invalid reward configuration: {exc}") from exc

        exploration_order_raw = payload["exploration_order"]
        if not isinstance(exploration_order_raw, list):
            raise CorruptedStateError("exploration_order must be a list")
        exploration_order = [_validated_action(value) for value in exploration_order_raw]
        if len(exploration_order) != len(actions) or set(exploration_order) != set(actions):
            raise CorruptedStateError("exploration_order must be a permutation of actions")

        return cls(
            actions=actions,
            counts=counts,
            cumulative_rewards=cumulative_rewards,
            average_rewards=average_rewards,
            cumulative_raw_rewards=cumulative_raw_rewards,
            total_decisions=total_decisions,
            seed=seed,
            exploration_weight=exploration_weight,
            reward_bounds=(reward_config.minimum, reward_config.maximum),
            normalize_rewards=normalize_rewards,
            exploration_order=exploration_order,
            pending_counts=pending_counts,
            version=version,
        )


class StateStore:
    """Load and atomically save :class:`LearnerState` objects as JSON."""

    def __init__(self, path: str | Path = DEFAULT_STATE_PATH) -> None:
        self.path = Path(path)

    @property
    def exists(self) -> bool:
        """Return whether a state file exists at the configured path."""
        return self.path.exists()

    def load(self) -> LearnerState | None:
        """Load state, returning ``None`` when the file does not exist.

        Malformed or incompatible files raise a ``StateError`` subclass rather
        than silently starting a fresh learner and overwriting prior learning.
        """
        if not self.path.exists():
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            raise StateError(f"could not read learner state from {self.path}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CorruptedStateError(
                f"learner state at {self.path} is not valid JSON"
            ) from exc
        return LearnerState.from_dict(payload)

    def save(self, state: LearnerState) -> None:
        """Validate and atomically persist a learner state."""
        if not isinstance(state, LearnerState):
            raise TypeError("state must be a LearnerState instance")
        payload = state.to_dict()
        LearnerState.from_dict(payload)
        self._atomic_write(payload)

    def delete(self) -> None:
        """Delete the persisted state if it exists."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            return
        except OSError as exc:
            raise StateError(f"could not delete learner state at {self.path}") from exc

    def _atomic_write(self, payload: Mapping[str, Any]) -> None:
        parent = self.path.parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StateError(f"could not create state directory {parent}") from exc

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        except (OSError, TypeError, ValueError) as exc:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise StateError(f"could not save learner state to {self.path}") from exc


def load_state(path: str | Path = DEFAULT_STATE_PATH) -> LearnerState | None:
    """Load learner state from ``path``, returning ``None`` when absent."""
    return StateStore(path).load()


def save_state(
    state: LearnerState, path: str | Path = DEFAULT_STATE_PATH
) -> None:
    """Validate and atomically save ``state`` to ``path``."""
    StateStore(path).save(state)


def _validated_action(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CorruptedStateError("actions must be positive integers")
    return value


def _parse_int_mapping(
    value: Any, actions: Sequence[int], name: str
) -> dict[int, int]:
    mapping = _require_mapping(value, name)
    parsed: dict[int, int] = {}
    for raw_key, raw_value in mapping.items():
        action = _action_key(raw_key, actions, name)
        if action in parsed:
            raise CorruptedStateError(f"{name} contains duplicate action {action}")
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise CorruptedStateError(f"{name} values must be integers")
        parsed[action] = raw_value
    _require_all_actions(parsed, actions, name)
    return parsed


def _parse_float_mapping(
    value: Any, actions: Sequence[int], name: str
) -> dict[int, float]:
    mapping = _require_mapping(value, name)
    parsed: dict[int, float] = {}
    for raw_key, raw_value in mapping.items():
        action = _action_key(raw_key, actions, name)
        if action in parsed:
            raise CorruptedStateError(f"{name} contains duplicate action {action}")
        parsed[action] = _finite_float(raw_value, f"{name}[{action}]")
    _require_all_actions(parsed, actions, name)
    return parsed


def _require_mapping(value: Any, name: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise CorruptedStateError(f"{name} must be a JSON object")
    return value


def _action_key(raw_key: Any, actions: Sequence[int], name: str) -> int:
    try:
        key = int(raw_key)
    except (TypeError, ValueError) as exc:
        raise CorruptedStateError(f"{name} contains an invalid action key") from exc
    if key not in actions:
        raise CorruptedStateError(f"{name} contains unexpected action {key}")
    return key


def _require_all_actions(parsed: Mapping[int, Any], actions: Sequence[int], name: str) -> None:
    missing = [action for action in actions if action not in parsed]
    if missing:
        raise CorruptedStateError(f"{name} is missing actions: {missing}")


def _finite_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise CorruptedStateError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise CorruptedStateError(f"{name} must be finite")
    return parsed
