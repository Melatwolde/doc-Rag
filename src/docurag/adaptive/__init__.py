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
from .feedback import LearnerFeedback, build_feedback
from .reward import (
    EvaluationInput,
    RewardBreakdown,
    RewardConfig as RewardCalculationConfig,
    compute_reward,
    compute_reward_breakdown,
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
    "EvaluationInput",
    "InvalidActionError",
    "InvalidRewardError",
    "LearnerFeedback",
    "LearnerState",
    "RewardBreakdown",
    "RewardCalculationConfig",
    "RewardConfig",
    "RewardOutcome",
    "Selection",
    "STATE_VERSION",
    "StateError",
    "StateStore",
    "StateVersionError",
    "UCBBandit",
    "build_feedback",
    "compute_reward",
    "compute_reward_breakdown",
    "load_state",
    "save_state",
]
