"""Decision controller connecting the UCB learner to the DocuRAG pipeline."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .errors import StateError
from .state import DEFAULT_STATE_PATH, LearnerState, StateStore
from .ucb import RewardOutcome, Selection, UCBBandit

_DEFAULT_ACTIONS = (3, 5, 8)


class AdaptiveController:
    """Choose retrieval depth with UCB1 and persist the learner's experience.

    The controller does not decide whether an answer is correct. It expects the
    reward engine to call :meth:`record_feedback` with a numerical reward after
    each evaluated question.

    Parameters
    ----------
    actions:
        Retrieval depths to choose between. ``None`` uses ``(3, 5, 8)`` for a
        fresh learner and the saved action set when loading existing state.
    exploration_weight:
        UCB1 exploration coefficient used for a fresh learner.
    seed:
        Seed used for deterministic initial exploration and tie-breaking.
    state_path:
        JSON file used to persist learned statistics.
    reward_bounds:
        Accepted raw reward range for a fresh learner.
    normalize_rewards:
        Whether to linearly normalize rewards within ``reward_bounds`` to
        ``[0, 1]`` before updating UCB statistics.
    auto_load:
        Load an existing state file when present. Loaded state is authoritative.
    auto_save:
        Save state after every feedback update and explicit reset.
    """

    def __init__(
        self,
        actions: Sequence[int] | None = None,
        exploration_weight: float = 1.414,
        seed: int | None = None,
        state_path: str | Path = DEFAULT_STATE_PATH,
        reward_bounds: tuple[float, float] = (0.0, 1.0),
        normalize_rewards: bool = False,
        auto_load: bool = True,
        auto_save: bool = True,
    ) -> None:
        self.state_store = StateStore(state_path)
        self.auto_save = auto_save
        requested_actions = _DEFAULT_ACTIONS if actions is None else tuple(actions)

        loaded: LearnerState | None = None
        if auto_load:
            loaded = self.state_store.load()

        if loaded is not None:
            if actions is not None and tuple(actions) != tuple(loaded.actions):
                raise StateError(
                    "loaded state actions do not match the requested actions "
                    f"({loaded.actions} != {list(actions)}); reset the learner to "
                    "start a new experiment"
                )
            self.bandit = UCBBandit.from_state(loaded)
        else:
            self.bandit = UCBBandit(
                actions=requested_actions,
                exploration_weight=exploration_weight,
                seed=seed,
                reward_bounds=reward_bounds,
                normalize_rewards=normalize_rewards,
            )

        self._fresh_actions = self.bandit.actions
        self._fresh_exploration_weight = self.bandit.exploration_weight
        self._fresh_seed = self.bandit.seed
        self._fresh_reward_bounds = (
            self.bandit.reward_config.minimum,
            self.bandit.reward_config.maximum,
        )
        self._fresh_normalize_rewards = self.bandit.reward_config.normalize

        self._decision_log: list[dict[str, Any]] = []
        self._pending_decision_indices: list[int] = []
        self._decision_counter = self.bandit.total_decisions

    @property
    def actions(self) -> tuple[int, ...]:
        """The retrieval depths currently available to the learner."""
        return self.bandit.actions

    @property
    def seed(self) -> int | None:
        """The random seed preserved by the learner."""
        return self.bandit.seed

    @property
    def total_decisions(self) -> int:
        """Number of feedback updates recorded by the learner."""
        return self.bandit.total_decisions

    def select_action(self) -> int:
        """Return the next retrieval depth: one of the configured actions."""
        selection = self.bandit.select_action_with_details()
        self._record_selection(selection)
        return selection.action

    def record_feedback(self, action: int, reward: float) -> RewardOutcome:
        """Forward externally computed feedback to the UCB learner.

        ``reward`` is supplied by the reward engine. It must be finite and lie
        within the configured reward bounds. The method returns both raw and
        normalized rewards for logging by the caller.
        """
        outcome = self.bandit.update(action=action, reward=reward)
        self._attach_reward_to_decision(action, outcome)
        if self.auto_save:
            self.save_state()
        return outcome

    def update(self, action: int, reward: float) -> RewardOutcome:
        """Backward-compatible alias for :meth:`record_feedback`.

        New integrations must use ``record_feedback`` so the source of the
        value is explicit.  Keeping this tiny delegation prevents older
        callers from maintaining a second update implementation.
        """
        return self.record_feedback(action, reward)

    def get_statistics(self) -> dict[str, Any]:
        """Return current learner statistics and decision-log metadata."""
        statistics = self.bandit.get_statistics()
        statistics["pending_decisions"] = len(self._pending_decision_indices)
        statistics["logged_decisions"] = len(self._decision_log)
        return statistics

    def get_decision_log(self) -> list[dict[str, Any]]:
        """Return a copy of every decision recorded by this controller."""
        return copy.deepcopy(self._decision_log)

    def save_state(self) -> None:
        """Persist the learner's statistics to the configured JSON file."""
        self.state_store.save(self.bandit.to_state())

    def load_state(self) -> bool:
        """Reload persisted state, returning ``False`` when no state exists."""
        state = self.state_store.load()
        if state is None:
            return False
        self.bandit = UCBBandit.from_state(state)
        self._decision_counter = self.bandit.total_decisions
        self._decision_log.clear()
        self._pending_decision_indices.clear()
        return True

    def reset(self) -> None:
        """Explicitly discard persisted experience and start a fresh learner."""
        self.state_store.delete()
        self.bandit = UCBBandit(
            actions=self._fresh_actions,
            exploration_weight=self._fresh_exploration_weight,
            seed=self._fresh_seed,
            reward_bounds=self._fresh_reward_bounds,
            normalize_rewards=self._fresh_normalize_rewards,
        )
        self._decision_log.clear()
        self._pending_decision_indices.clear()
        self._decision_counter = 0
        if self.auto_save:
            self.save_state()

    def _record_selection(self, selection: Selection) -> None:
        self._decision_counter += 1
        record: dict[str, Any] = {
            **selection.to_dict(),
            "decision": self._decision_counter,
            "decision_number": self._decision_counter,
            "selected_action": selection.action,
            "exploration_status": selection.mode,
            "reward": None,
            "raw_reward": None,
            "normalized_reward": None,
        }
        self._decision_log.append(record)
        self._pending_decision_indices.append(len(self._decision_log) - 1)

    def _attach_reward_to_decision(
        self, action: int, outcome: RewardOutcome
    ) -> None:
        for index in list(self._pending_decision_indices):
            record = self._decision_log[index]
            if record["action"] == action:
                record["reward"] = outcome.normalized
                record["raw_reward"] = outcome.raw
                record["normalized_reward"] = outcome.normalized
                self._pending_decision_indices.remove(index)
                return
