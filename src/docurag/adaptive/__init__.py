"""Adaptive retrieval-depth learning with a UCB1 multi-armed bandit."""

from .controller import AdaptiveController
from .errors import (
    AdaptiveLearningError,
    CorruptedStateError,
    InvalidActionError,
    InvalidRewardError,
    StateError,
    StateVersionError,
)
from .state import (
    DEFAULT_STATE_PATH,
    STATE_VERSION,
    LearnerState,
    RewardConfig,
    StateStore,
    load_state,
    save_state,
)
from .ucb import RewardOutcome, Selection, UCBBandit

__all__ = [
    "AdaptiveController",
    "AdaptiveLearningError",
    "CorruptedStateError",
    "DEFAULT_STATE_PATH",
    "InvalidActionError",
    "InvalidRewardError",
    "LearnerState",
    "RewardConfig",
    "RewardOutcome",
    "Selection",
    "STATE_VERSION",
    "StateError",
    "StateStore",
    "StateVersionError",
    "UCBBandit",
    "load_state",
    "save_state",
]
