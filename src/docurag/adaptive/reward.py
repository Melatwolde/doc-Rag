"""Configurable, deterministic reward computation for adaptive DocuRAG."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def _validate_non_negative_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return parsed


def _validate_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number")
    return parsed


def _coerce_chunk_ids(value: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of chunk ID strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class RewardConfig:
    """Weights, penalties, latency bounds, and output range for reward scoring.

    The default bounds ``[0.0, 1.0]`` match the default ``[0, 1]`` reward
    contract expected by :class:`docurag.adaptive.AdaptiveController`.
    """

    correct_answer_weight: float = 0.65
    citation_weight: float = 0.35
    correct_abstention_reward: float = 1.0
    safe_abstention_baseline: float = 0.40
    unnecessary_refusal_penalty: float = 0.25
    hallucination_penalty: float = 0.70
    missing_citation_penalty: float = 0.20
    wrong_citation_penalty: float = 0.20
    latency_weight: float = 0.10
    max_latency_ms: float = 2000.0
    min_reward: float = 0.0
    max_reward: float = 1.0

    def __post_init__(self) -> None:
        non_negative_fields = (
            "correct_answer_weight",
            "citation_weight",
            "correct_abstention_reward",
            "safe_abstention_baseline",
            "unnecessary_refusal_penalty",
            "hallucination_penalty",
            "missing_citation_penalty",
            "wrong_citation_penalty",
            "latency_weight",
        )
        for field_name in non_negative_fields:
            object.__setattr__(
                self,
                field_name,
                _validate_non_negative_finite(getattr(self, field_name), field_name),
            )

        max_latency_ms = _validate_non_negative_finite(
            self.max_latency_ms, "max_latency_ms"
        )
        if max_latency_ms <= 0.0:
            raise ValueError("max_latency_ms must be greater than zero")
        object.__setattr__(self, "max_latency_ms", max_latency_ms)

        min_reward = _validate_finite(self.min_reward, "min_reward")
        max_reward = _validate_finite(self.max_reward, "max_reward")
        if max_reward <= min_reward:
            raise ValueError("max_reward must be greater than min_reward")
        object.__setattr__(self, "min_reward", min_reward)
        object.__setattr__(self, "max_reward", max_reward)

        if self.correct_answer_weight + self.citation_weight <= 0.0:
            raise ValueError(
                "correct_answer_weight + citation_weight must be greater than zero"
            )


@dataclass(frozen=True)
class EvaluationInput:
    """Observed RAG evaluation outcome for a single query."""

    query_id: str
    answerable: bool
    abstained: bool
    answer_correct: bool = False
    is_hallucination: bool = False
    cited_chunk_ids: tuple[str, ...] = ()
    expected_chunk_ids: tuple[str, ...] = ()
    latency_ms: float = 0.0
    selected_k: int | None = None
    answer_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id must be a non-empty string")
        object.__setattr__(self, "answerable", bool(self.answerable))
        object.__setattr__(self, "abstained", bool(self.abstained))
        object.__setattr__(self, "answer_correct", bool(self.answer_correct))
        object.__setattr__(self, "is_hallucination", bool(self.is_hallucination))
        object.__setattr__(
            self,
            "cited_chunk_ids",
            _coerce_chunk_ids(self.cited_chunk_ids, "cited_chunk_ids"),
        )
        object.__setattr__(
            self,
            "expected_chunk_ids",
            _coerce_chunk_ids(self.expected_chunk_ids, "expected_chunk_ids"),
        )
        object.__setattr__(
            self,
            "latency_ms",
            _validate_non_negative_finite(self.latency_ms, "latency_ms"),
        )
        if self.selected_k is not None:
            if (
                isinstance(self.selected_k, bool)
                or not isinstance(self.selected_k, int)
                or self.selected_k <= 0
            ):
                raise ValueError("selected_k must be a positive integer or None")
        if self.answer_score is not None:
            score = _validate_non_negative_finite(self.answer_score, "answer_score")
            if score > 1.0:
                raise ValueError("answer_score must lie within [0.0, 1.0]")
            object.__setattr__(self, "answer_score", score)


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed component breakdown for a computed reward."""

    reward: float
    unclamped_reward: float
    answer_reward: float
    citation_reward: float
    abstention_reward: float
    hallucination_penalty: float
    citation_penalty: float
    refusal_penalty: float
    latency_penalty: float
    is_hallucination: bool
    correct_abstention: bool
    unnecessary_refusal: bool
    matched_chunk_ids: tuple[str, ...]
    wrong_chunk_ids: tuple[str, ...]
    missing_chunk_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the reward breakdown."""
        return {
            "reward": self.reward,
            "unclamped_reward": self.unclamped_reward,
            "answer_reward": self.answer_reward,
            "citation_reward": self.citation_reward,
            "abstention_reward": self.abstention_reward,
            "hallucination_penalty": self.hallucination_penalty,
            "citation_penalty": self.citation_penalty,
            "refusal_penalty": self.refusal_penalty,
            "latency_penalty": self.latency_penalty,
            "is_hallucination": self.is_hallucination,
            "correct_abstention": self.correct_abstention,
            "unnecessary_refusal": self.unnecessary_refusal,
            "matched_chunk_ids": list(self.matched_chunk_ids),
            "wrong_chunk_ids": list(self.wrong_chunk_ids),
            "missing_chunk_ids": list(self.missing_chunk_ids),
        }


def compute_reward_breakdown(
    evaluation: EvaluationInput,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute a deterministic scalar reward and component breakdown."""
    if not isinstance(evaluation, EvaluationInput):
        raise TypeError("evaluation must be an EvaluationInput instance")
    cfg = RewardConfig() if config is None else config
    if not isinstance(cfg, RewardConfig):
        raise TypeError("config must be a RewardConfig instance or None")

    cited_unique = tuple(dict.fromkeys(evaluation.cited_chunk_ids))
    expected_unique = tuple(dict.fromkeys(evaluation.expected_chunk_ids))
    expected_set = set(expected_unique)

    matched_chunk_ids = tuple(cid for cid in cited_unique if cid in expected_set)
    wrong_chunk_ids = tuple(cid for cid in cited_unique if cid not in expected_set)
    cited_set = set(cited_unique)
    missing_chunk_ids = tuple(cid for cid in expected_unique if cid not in cited_set)

    latency_penalty = cfg.latency_weight * min(
        1.0, evaluation.latency_ms / cfg.max_latency_ms
    )

    answer_reward = 0.0
    citation_reward = 0.0
    abstention_reward = 0.0
    hallucination_penalty = 0.0
    citation_penalty = 0.0
    refusal_penalty = 0.0
    effective_hallucination = False
    correct_abstention = False
    unnecessary_refusal = False

    if not evaluation.answerable:
        if evaluation.abstained and not evaluation.is_hallucination:
            correct_abstention = True
            abstention_reward = cfg.correct_abstention_reward
            if cited_unique:
                citation_penalty = cfg.wrong_citation_penalty
        else:
            effective_hallucination = True
            hallucination_penalty = cfg.hallucination_penalty
            if cited_unique:
                citation_penalty = cfg.wrong_citation_penalty
    elif evaluation.abstained:
        if evaluation.is_hallucination:
            effective_hallucination = True
            hallucination_penalty = cfg.hallucination_penalty
        else:
            unnecessary_refusal = True
            abstention_reward = cfg.safe_abstention_baseline
            refusal_penalty = cfg.unnecessary_refusal_penalty
        if cited_unique:
            citation_penalty = cfg.wrong_citation_penalty
    else:
        if evaluation.is_hallucination:
            effective_correctness = 0.0
        elif evaluation.answer_score is not None:
            effective_correctness = evaluation.answer_score
        else:
            effective_correctness = 1.0 if evaluation.answer_correct else 0.0

        if evaluation.is_hallucination or effective_correctness == 0.0:
            effective_hallucination = True
            hallucination_penalty = cfg.hallucination_penalty
            if expected_unique and not cited_unique:
                citation_penalty = cfg.missing_citation_penalty
            elif wrong_chunk_ids:
                citation_penalty = cfg.wrong_citation_penalty * (
                    len(wrong_chunk_ids) / len(cited_unique)
                )
        else:
            answer_reward = cfg.correct_answer_weight * effective_correctness
            if expected_unique:
                if not cited_unique:
                    citation_penalty = cfg.missing_citation_penalty
                else:
                    precision = len(matched_chunk_ids) / len(cited_unique)
                    recall = len(matched_chunk_ids) / len(expected_unique)
                    f1 = (
                        2.0 * precision * recall / (precision + recall)
                        if (precision + recall) > 0.0
                        else 0.0
                    )
                    citation_reward = cfg.citation_weight * f1
                    if wrong_chunk_ids:
                        citation_penalty = cfg.wrong_citation_penalty * (
                            len(wrong_chunk_ids) / len(cited_unique)
                        )
            else:
                if cited_unique:
                    citation_reward = cfg.citation_weight
                else:
                    citation_penalty = cfg.missing_citation_penalty

    unclamped = (
        answer_reward
        + citation_reward
        + abstention_reward
        - hallucination_penalty
        - citation_penalty
        - refusal_penalty
        - latency_penalty
    )
    clamped = float(max(cfg.min_reward, min(cfg.max_reward, unclamped)))

    return RewardBreakdown(
        reward=clamped,
        unclamped_reward=float(unclamped),
        answer_reward=float(answer_reward),
        citation_reward=float(citation_reward),
        abstention_reward=float(abstention_reward),
        hallucination_penalty=float(hallucination_penalty),
        citation_penalty=float(citation_penalty),
        refusal_penalty=float(refusal_penalty),
        latency_penalty=float(latency_penalty),
        is_hallucination=effective_hallucination,
        correct_abstention=correct_abstention,
        unnecessary_refusal=unnecessary_refusal,
        matched_chunk_ids=matched_chunk_ids,
        wrong_chunk_ids=wrong_chunk_ids,
        missing_chunk_ids=missing_chunk_ids,
    )


def compute_reward(
    evaluation: EvaluationInput,
    config: RewardConfig | None = None,
) -> float:
    """Compute a deterministic scalar reward clamped to ``[min_reward, max_reward]``."""
    return compute_reward_breakdown(evaluation, config=config).reward
