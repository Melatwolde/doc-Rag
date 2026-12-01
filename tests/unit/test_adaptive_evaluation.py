from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "adaptive_evaluation",
    ROOT_DIR / "evaluate_adaptive.py",
)
assert SPEC is not None and SPEC.loader is not None
adaptive_evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adaptive_evaluation)


def test_fixed_policy_always_retrieves_five() -> None:
    policy = adaptive_evaluation.FixedKPolicy()

    assert [policy.select_k() for _ in range(3)] == [5, 5, 5]


def test_ucb1_explores_each_arm_then_favors_higher_reward() -> None:
    policy = adaptive_evaluation.UCB1Policy(arms=(1, 2), seed=7)
    first = policy.select_k()
    policy.update(first, 0.0)
    second = policy.select_k()
    assert second != first
    policy.update(second, 1.0)

    for _ in range(20):
        selected = policy.select_k()
        policy.update(selected, float(selected == second))

    assert policy.counts[second] > policy.counts[first]


def test_ucb1_rejects_invalid_rewards() -> None:
    policy = adaptive_evaluation.UCB1Policy(arms=(1,), seed=1)

    with pytest.raises(ValueError, match="finite"):
        policy.update(1, math.nan)


def test_response_scoring_includes_abstention_and_citation_precision() -> None:
    answerable_case = {
        "is_answerable": True,
        "relevant_chunk_ids": ["relevant"],
        "expected_keywords": ["refresh", "token"],
    }
    answerable_response = {
        "is_abstaining": False,
        "answer": "Refresh the token",
        "citations": ["relevant", "irrelevant"],
    }
    metrics = adaptive_evaluation.score_response(answerable_case, answerable_response)
    assert metrics == {
        # 0.65 answer reward + citation F1 contribution - wrong-citation penalty.
        "reward": pytest.approx(0.7833333333333333),
        "answer_accuracy": 1.0,
        "citation_accuracy": 0.5,
    }

    unanswerable_case = {
        "is_answerable": False,
        "relevant_chunk_ids": [],
        "expected_keywords": [],
    }
    assert adaptive_evaluation.score_response(
        unanswerable_case,
        {"is_abstaining": True, "citations": []},
    )["reward"] == 1.0


def test_nearest_rank_p95_and_benchmark_validation() -> None:
    assert adaptive_evaluation.percentile_95([1.0, 2.0, 3.0, 4.0]) == 4.0
    with pytest.raises(ValueError, match="at least one latency"):
        adaptive_evaluation.percentile_95([])

    train, held_out = adaptive_evaluation._validate_benchmark(
        json.loads(
            (ROOT_DIR / "data" / "benchmark" / "adaptive_questions.json")
            .read_text(encoding="utf-8")
        )
    )
    assert len(train) == 8
    assert len(held_out) == 8


def test_seed_summary_uses_sample_standard_deviation() -> None:
    per_seed = [
        {
            "seed": seed,
            "system": system,
            "mean_reward": reward,
            "mean_answer_accuracy": reward,
            "mean_citation_accuracy": reward,
            "mean_response_time_sec": 1.0,
            "p95_latency_sec": 2.0,
            "mean_selected_k": 5.0,
        }
        for system in ("fixed_k5", "ucb1")
        for seed, reward in ((1, 0.0), (2, 0.5), (3, 1.0))
    ]

    summary = adaptive_evaluation._aggregate_summary(per_seed)
    adaptive_reward = next(
        row for row in summary
        if row["system"] == "ucb1" and row["metric"] == "mean_reward"
    )
    assert adaptive_reward["mean"] == 0.5
    assert adaptive_reward["std"] == pytest.approx(0.5)
