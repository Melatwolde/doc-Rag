"""Exceptions raised by the adaptive retrieval learner."""

from __future__ import annotations


class AdaptiveLearningError(Exception):
    """Base exception for adaptive retrieval learning failures."""


class InvalidActionError(AdaptiveLearningError, ValueError):
    """Raised when an action is not part of the configured action set."""


class InvalidRewardError(AdaptiveLearningError, ValueError):
    """Raised when a reward is non-finite or violates the configured bounds."""


class StateError(AdaptiveLearningError):
    """Base exception for learner-state loading and saving failures."""


class StateVersionError(StateError):
    """Raised when a persisted state uses an unsupported format version."""


class CorruptedStateError(StateError):
    """Raised when a persisted state is malformed or internally inconsistent."""
