"""A dependency-free UCB1 multi-armed bandit.

The bandit chooses one of several retrieval depths. Each action is represented
by the number of document chunks that should be passed downstream: ``3``, ``5``
or ``8`` by default. Rewards are supplied externally by the reward engine.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .errors import InvalidActionError, StateError
from .state import LearnerState, RewardConfig

_ACTION_MODE_INITIAL = "initial_exploration"
_ACTION_MODE_EXPLORATION = "exploration"
_ACTION_MODE_EXPLOITATION = "exploitation"


@dataclass(frozen=True)
class RewardOutcome:
    """The raw reward supplied by the caller and the value used by UCB1."""

    raw: float
    normalized: float


@dataclass(frozen=True)
class Selection:
    """Details about one action selection, suitable for decision logging."""

    action: int
    mode: str
    total_decisions: int
    ucb_scores: dict[int, float | None]
    average_rewards: dict[int, float]
    selection_counts: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of the selection."""
        return {
            "action": self.action,
            "mode": self.mode,
            "total_decisions": self.total_decisions,
            "ucb_scores": {
                str(action): score for action, score in self.ucb_scores.items()
            },
            "average_rewards": {
                str(action): value for action, value in self.average_rewards.items()
            },
            "selection_counts": {
                str(action): value for action, value in self.selection_counts.items()
            },
        }


class UCBBandit:
    """Upper Confidence Bound (UCB1) learner over retrieval-depth actions.

    Parameters
    ----------
    actions:
        Positive retrieval depths to choose between. Defaults to ``(3, 5, 8)``.
    exploration_weight:
        The UCB1 exploration coefficient ``c``. Must be finite and non-negative.
    seed:
        Seed for the learner's private random number generator. The seed
        determines initial-exploration order and deterministic tie-breaking.
    reward_bounds:
        Accepted raw reward range. Rewards outside this range are rejected.
    normalize_rewards:
        When true, rewards within ``reward_bounds`` are linearly mapped to
        ``[0, 1]``. When false, the bounds themselves must lie within ``[0, 1]``.
    exploration_order:
        Optional explicit permutation of ``actions`` used for initial
        exploration and tie-breaking. Primarily used when restoring state.
    """

    def __init__(
        self,
        actions: Sequence[int] = (3, 5, 8),
        exploration_weight: float = 1.414,
        seed: int | None = None,
        reward_bounds: tuple[float, float] = (0.0, 1.0),
        normalize_rewards: bool = False,
        exploration_order: Sequence[int] | None = None,
    ) -> None:
        self.actions = self._validated_actions(actions)
        self.exploration_weight = self._validated_exploration_weight(exploration_weight)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        self.seed = seed
        self.reward_config = RewardConfig(
            minimum=reward_bounds[0],
            maximum=reward_bounds[1],
            normalize=normalize_rewards,
        )

        if exploration_order is None:
            self._exploration_order = self._seeded_exploration_order(self.actions, seed)
        else:
            order = tuple(exploration_order)
            if len(order) != len(self.actions) or set(order) != set(self.actions):
                raise ValueError("exploration_order must be a permutation of actions")
            self._exploration_order = order
        self._priority = {
            action: index for index, action in enumerate(self._exploration_order)
        }

        self._counts: dict[int, int] = {action: 0 for action in self.actions}
        self._pending_counts: dict[int, int] = {action: 0 for action in self.actions}
        self._cumulative_rewards: dict[int, float] = {
            action: 0.0 for action in self.actions
        }
        self._cumulative_raw_rewards: dict[int, float] = {
            action: 0.0 for action in self.actions
        }
        self._last_selection: Selection | None = None

    @property
    def total_decisions(self) -> int:
        """Total number of completed decisions (feedback updates)."""
        return sum(self._counts.values())

    @property
    def exploration_order(self) -> tuple[int, ...]:
        """The seeded action order used for initial exploration and ties."""
        return self._exploration_order

    @property
    def last_selection(self) -> Selection | None:
        """The most recent selection, or ``None`` before the first selection."""
        return self._last_selection

    def get_count(self, action: int) -> int:
        """Return how many times ``action`` has been selected."""
        return self._counts[self._validated_action(action)]

    def get_cumulative_reward(self, action: int) -> float:
        """Return the cumulative normalized reward for ``action``."""
        return self._cumulative_rewards[self._validated_action(action)]

    def get_average_reward(self, action: int) -> float:
        """Return the average normalized reward for ``action``."""
        action = self._validated_action(action)
        count = self._counts[action]
        return self._cumulative_rewards[action] / count if count else 0.0

    def get_ucb_scores(self) -> dict[int, float | None]:
        """Calculate the current UCB1 score for every action.

        Unvisited actions have no finite UCB score yet and are reported as
        ``None``. They are handled by initial exploration before the formula is
        applied.
        """
        total = self.total_decisions
        scores: dict[int, float | None] = {}
        for action in self.actions:
            count = self._counts[action]
            if count == 0 or total == 0:
                scores[action] = None
                continue
            average = self._cumulative_rewards[action] / count
            bonus = self.exploration_weight * math.sqrt(math.log(total) / count)
            scores[action] = average + bonus
        return scores

    def select_action(self) -> int:
        """Select the next retrieval depth."""
        return self.select_action_with_details().action

    def select_action_with_details(self) -> Selection:
        """Select an action and return the statistics used for the decision."""
        scores = self.get_ucb_scores()
        averages = {
            action: self.get_average_reward(action) for action in self.actions
        }
        counts = dict(self._counts)

        unvisited = [
            action for action in self._exploration_order if self._counts[action] == 0
        ]
        if unvisited:
            action = unvisited[0]
            mode = _ACTION_MODE_INITIAL
        else:
            action = max(
                self.actions,
                key=lambda candidate: (
                    scores[candidate]
                    if scores[candidate] is not None
                    else float("-inf"),
                    -self._priority[candidate],
                ),
            )
            best_average_action = max(
                self.actions,
                key=lambda candidate: (
                    averages[candidate],
                    -self._priority[candidate],
                ),
            )
            mode = (
                _ACTION_MODE_EXPLOITATION
                if action == best_average_action
                else _ACTION_MODE_EXPLORATION
            )

        selection = Selection(
            action=action,
            mode=mode,
            total_decisions=self.total_decisions,
            ucb_scores=scores,
            average_rewards=averages,
            selection_counts=counts,
        )
        self._counts[action] += 1
        self._pending_counts[action] += 1
        self._last_selection = selection
        return selection

    def update(self, action: int, reward: float) -> RewardOutcome:
        """Incorporate externally supplied feedback for ``action``.

        Returns both the raw reward and the normalized reward that UCB1 uses.
        Invalid actions, non-finite rewards, and out-of-bounds rewards raise a
        descriptive exception instead of being silently clipped.
        """
        action = self._validated_action(action)
        normalized = self.reward_config.normalize_reward(reward)
        raw = float(reward)

        if self._pending_counts[action] > 0:
            self._pending_counts[action] -= 1
        else:
            self._counts[action] += 1
        self._cumulative_rewards[action] += normalized
        self._cumulative_raw_rewards[action] += raw
        return RewardOutcome(raw=raw, normalized=normalized)

    def get_statistics(self) -> dict[str, Any]:
        """Return learner statistics as JSON-serializable dictionaries."""
        scores = self.get_ucb_scores()
        counts = {action: self._counts[action] for action in self.actions}
        average_rewards = {
            action: self.get_average_reward(action) for action in self.actions
        }
        average_raw_rewards = {
            action: (
                self._cumulative_raw_rewards[action] / self._counts[action]
                if self._counts[action]
                else 0.0
            )
            for action in self.actions
        }
        return {
            "total_decisions": self.total_decisions,
            "actions": list(self.actions),
            "selection_counts": {
                str(action): value for action, value in counts.items()
            },
            "counts": {str(action): value for action, value in counts.items()},
            "cumulative_rewards": {
                str(action): self._cumulative_rewards[action]
                for action in self.actions
            },
            "average_rewards": {
                str(action): value for action, value in average_rewards.items()
            },
            "cumulative_raw_rewards": {
                str(action): self._cumulative_raw_rewards[action]
                for action in self.actions
            },
            "average_raw_rewards": {
                str(action): value for action, value in average_raw_rewards.items()
            },
            "ucb_scores": {
                str(action): score for action, score in scores.items()
            },
            "exploration_weight": self.exploration_weight,
            "seed": self.seed,
            "reward_bounds": [
                self.reward_config.minimum,
                self.reward_config.maximum,
            ],
            "normalize_rewards": self.reward_config.normalize,
            "exploration_order": list(self._exploration_order),
        }

    def to_state(self) -> LearnerState:
        """Create a serializable snapshot of the learner."""
        return LearnerState(
            actions=list(self.actions),
            counts=dict(self._counts),
            cumulative_rewards=dict(self._cumulative_rewards),
            average_rewards={
                action: self.get_average_reward(action) for action in self.actions
            },
            cumulative_raw_rewards=dict(self._cumulative_raw_rewards),
            total_decisions=self.total_decisions,
            seed=self.seed,
            exploration_weight=self.exploration_weight,
            reward_bounds=(
                self.reward_config.minimum,
                self.reward_config.maximum,
            ),
            normalize_rewards=self.reward_config.normalize,
            exploration_order=list(self._exploration_order),
            pending_counts=dict(self._pending_counts),
        )

    @classmethod
    def from_state(cls, state: LearnerState) -> "UCBBandit":
        """Restore a learner from a previously saved snapshot."""
        if not isinstance(state, LearnerState):
            raise TypeError("state must be a LearnerState instance")

        bandit = cls(
            actions=state.actions,
            exploration_weight=state.exploration_weight,
            seed=state.seed,
            reward_bounds=state.reward_bounds,
            normalize_rewards=state.normalize_rewards,
            exploration_order=state.exploration_order,
        )

        if set(state.counts) != set(bandit.actions):
            raise StateError("state counts do not match the configured actions")
        if set(state.cumulative_rewards) != set(bandit.actions):
            raise StateError("state cumulative rewards do not match the configured actions")
        if set(state.cumulative_raw_rewards) != set(bandit.actions):
            raise StateError("state raw rewards do not match the configured actions")
        if state.total_decisions != sum(state.counts.values()):
            raise StateError("state total decisions do not match action counts")
        if set(state.pending_counts) - set(bandit.actions):
            raise StateError("state pending counts do not match the configured actions")

        for action in bandit.actions:
            count = state.counts[action]
            pending = state.pending_counts.get(action, 0)
            cumulative = state.cumulative_rewards[action]
            if count < 0:
                raise StateError("state action counts must be non-negative")
            if pending < 0 or pending > count:
                raise StateError("state pending counts are inconsistent with action counts")
            if not math.isfinite(cumulative):
                raise StateError("state cumulative rewards must be finite")
            expected_average = cumulative / count if count else 0.0
            if not math.isclose(
                state.average_rewards[action],
                expected_average,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise StateError("state average rewards are inconsistent")
            if not math.isfinite(state.cumulative_raw_rewards[action]):
                raise StateError("state raw reward totals must be finite")

        bandit._counts = {action: state.counts[action] for action in bandit.actions}
        bandit._pending_counts = {
            action: state.pending_counts.get(action, 0) for action in bandit.actions
        }
        bandit._cumulative_rewards = {
            action: state.cumulative_rewards[action] for action in bandit.actions
        }
        bandit._cumulative_raw_rewards = {
            action: state.cumulative_raw_rewards[action] for action in bandit.actions
        }
        return bandit

    def _validated_action(self, action: int) -> int:
        if isinstance(action, bool) or not isinstance(action, int):
            raise InvalidActionError("action must be an integer")
        if action not in self._counts:
            raise InvalidActionError(
                f"action {action!r} is not available; choose from {list(self.actions)}"
            )
        return action

    @staticmethod
    def _seeded_exploration_order(
        actions: Sequence[int], seed: int | None
    ) -> tuple[int, ...]:
        if seed is None:
            order = list(actions)
            random.Random().shuffle(order)
            return tuple(order)
        return tuple(
            sorted(
                actions,
                key=lambda action: hashlib.sha256(
                    f"docurag-ucb1:{seed}:{action}".encode("utf-8")
                ).digest(),
            )
        )

    @staticmethod
    def _validated_actions(actions: Sequence[int]) -> tuple[int, ...]:
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise ValueError("actions must be a non-empty sequence of integers")
        parsed = tuple(actions)
        if not parsed:
            raise ValueError("actions must not be empty")
        for action in parsed:
            if isinstance(action, bool) or not isinstance(action, int) or action <= 0:
                raise InvalidActionError("actions must be positive integers")
        if len(set(parsed)) != len(parsed):
            raise InvalidActionError("actions must be unique")
        return parsed

    @staticmethod
    def _validated_exploration_weight(value: float) -> float:
        try:
            weight = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("exploration_weight must be a finite non-negative number") from exc
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("exploration_weight must be a finite non-negative number")
        return weight
