"""Structured feedback packaging and UCB controller integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .controller import AdaptiveController
from .reward import (
    EvaluationInput,
    RewardBreakdown,
    RewardConfig,
    compute_reward_breakdown,
)


@dataclass(frozen=True)
class LearnerFeedback:
    """Structured feedback payload produced from one RAG evaluation outcome."""

    query_id: str
    selected_k: int | None
    reward: float
    normalized_reward: float
    answerable: bool
    abstained: bool
    answer_correct: bool
    is_hallucination: bool
    correct_abstention: bool
    unnecessary_refusal: bool
    matched_chunk_ids: tuple[str, ...]
    wrong_chunk_ids: tuple[str, ...]
    missing_chunk_ids: tuple[str, ...]
    latency_ms: float
    controller_updated: bool
    breakdown: RewardBreakdown

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable diagnostic payload."""
        return {
            "query_id": self.query_id,
            "selected_k": self.selected_k,
            "reward": self.reward,
            "normalized_reward": self.normalized_reward,
            "answerable": self.answerable,
            "abstained": self.abstained,
            "answer_correct": self.answer_correct,
            "is_hallucination": self.is_hallucination,
            "correct_abstention": self.correct_abstention,
            "unnecessary_refusal": self.unnecessary_refusal,
            "matched_chunk_ids": list(self.matched_chunk_ids),
            "wrong_chunk_ids": list(self.wrong_chunk_ids),
            "missing_chunk_ids": list(self.missing_chunk_ids),
            "latency_ms": self.latency_ms,
            "controller_updated": self.controller_updated,
            "breakdown": self.breakdown.to_dict(),
        }


def build_feedback(
    evaluation: EvaluationInput,
    controller: AdaptiveController | None = None,
    selected_k: int | None = None,
    reward_config: RewardConfig | None = None,
) -> LearnerFeedback:
    """Score an evaluation outcome and optionally update the UCB controller."""
    if not isinstance(evaluation, EvaluationInput):
        raise TypeError("evaluation must be an EvaluationInput instance")

    action = evaluation.selected_k if selected_k is None else selected_k
    if action is not None and (
        isinstance(action, bool) or not isinstance(action, int) or action <= 0
    ):
        raise ValueError("selected_k must be a positive integer or None")

    breakdown = compute_reward_breakdown(evaluation, config=reward_config)

    if controller is not None:
        if not isinstance(controller, AdaptiveController):
            raise TypeError("controller must be an AdaptiveController instance or None")
        if action is None:
            raise ValueError(
                "selected_k must be provided on EvaluationInput or passed to "
                "build_feedback when updating a controller"
            )
        outcome = controller.record_feedback(action=action, reward=breakdown.reward)
        normalized_reward = outcome.normalized
        controller_updated = True
    else:
        normalized_reward = breakdown.reward
        controller_updated = False

    return LearnerFeedback(
        query_id=evaluation.query_id,
        selected_k=action,
        reward=breakdown.reward,
        normalized_reward=normalized_reward,
        answerable=evaluation.answerable,
        abstained=evaluation.abstained,
        answer_correct=evaluation.answer_correct and not breakdown.is_hallucination,
        is_hallucination=breakdown.is_hallucination,
        correct_abstention=breakdown.correct_abstention,
        unnecessary_refusal=breakdown.unnecessary_refusal,
        matched_chunk_ids=breakdown.matched_chunk_ids,
        wrong_chunk_ids=breakdown.wrong_chunk_ids,
        missing_chunk_ids=breakdown.missing_chunk_ids,
        latency_ms=evaluation.latency_ms,
        controller_updated=controller_updated,
        breakdown=breakdown,
    )
