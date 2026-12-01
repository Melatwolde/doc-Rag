"""Unit tests for the adaptive reward engine, feedback builder, and benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from docurag.adaptive import (
    AdaptiveController,
    EvaluationInput,
    LearnerFeedback,
    build_feedback,
    compute_reward,
    compute_reward_breakdown,
)
from docurag.adaptive.reward import RewardConfig


ROOT_DIR = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark" / "labelled_benchmark.json"
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"


def test_correct_answer_with_accurate_citations_scores_maximum():
    evaluation = EvaluationInput(
        query_id="q-correct",
        answerable=True,
        abstained=False,
        answer_correct=True,
        cited_chunk_ids=["c1", "c2"],
        expected_chunk_ids=["c1", "c2"],
        latency_ms=0.0,
    )
    breakdown = compute_reward_breakdown(evaluation)

    assert breakdown.reward == pytest.approx(1.0)
    assert breakdown.answer_reward == pytest.approx(0.65)
    assert breakdown.citation_reward == pytest.approx(0.35)
    assert breakdown.hallucination_penalty == 0.0
    assert breakdown.citation_penalty == 0.0
    assert breakdown.refusal_penalty == 0.0
    assert breakdown.latency_penalty == 0.0
    assert breakdown.matched_chunk_ids == ("c1", "c2")
    assert breakdown.wrong_chunk_ids == ()
    assert breakdown.missing_chunk_ids == ()
    assert compute_reward(evaluation) == pytest.approx(1.0)


def test_correct_abstention_on_unanswerable_query():
    clean_abstention = EvaluationInput(
        query_id="q-unans-ok",
        answerable=False,
        abstained=True,
        cited_chunk_ids=[],
        expected_chunk_ids=[],
        latency_ms=0.0,
    )
    breakdown = compute_reward_breakdown(clean_abstention)
    assert breakdown.reward == pytest.approx(1.0)
    assert breakdown.correct_abstention is True
    assert breakdown.is_hallucination is False

    spurious_citation_abstention = EvaluationInput(
        query_id="q-unans-spurious",
        answerable=False,
        abstained=True,
        cited_chunk_ids=["c1"],
        expected_chunk_ids=[],
        latency_ms=0.0,
    )
    spurious_breakdown = compute_reward_breakdown(spurious_citation_abstention)
    assert spurious_breakdown.correct_abstention is True
    assert spurious_breakdown.citation_penalty == pytest.approx(0.20)
    assert spurious_breakdown.reward < clean_abstention.latency_ms + 1.0
    assert spurious_breakdown.reward == pytest.approx(0.80)


def test_hallucination_and_unsupported_answer_penalties():
    # Answering an unanswerable question is a hallucination.
    unanswerable_hallucination = EvaluationInput(
        query_id="q-unans-halluc",
        answerable=False,
        abstained=False,
        answer_correct=False,
        cited_chunk_ids=["c1"],
        expected_chunk_ids=[],
        latency_ms=0.0,
    )
    b1 = compute_reward_breakdown(unanswerable_hallucination)
    assert b1.is_hallucination is True
    assert b1.hallucination_penalty == pytest.approx(0.70)
    assert b1.unclamped_reward < 0.0
    assert b1.reward == pytest.approx(0.0)

    # Explicit hallucination flag on an answerable question zeroes answer/citation credit.
    flagged_hallucination = EvaluationInput(
        query_id="q-ans-halluc",
        answerable=True,
        abstained=False,
        answer_correct=True,
        is_hallucination=True,
        cited_chunk_ids=["c1"],
        expected_chunk_ids=["c1"],
        latency_ms=0.0,
    )
    b2 = compute_reward_breakdown(flagged_hallucination)
    assert b2.is_hallucination is True
    assert b2.answer_reward == 0.0
    assert b2.citation_reward == 0.0
    assert b2.hallucination_penalty == pytest.approx(0.70)
    assert b2.reward == pytest.approx(0.0)

    # Incorrect answer on answerable question also incurs unsupported/hallucination penalty.
    wrong_answer = EvaluationInput(
        query_id="q-ans-wrong",
        answerable=True,
        abstained=False,
        answer_correct=False,
        cited_chunk_ids=["c1"],
        expected_chunk_ids=["c1"],
        latency_ms=0.0,
    )
    b3 = compute_reward_breakdown(wrong_answer)
    assert b3.is_hallucination is True
    assert b3.reward == pytest.approx(0.0)


def test_missing_and_wrong_citation_penalties():
    perfect = compute_reward(
        EvaluationInput(
            query_id="q-cit-perfect",
            answerable=True,
            abstained=False,
            answer_correct=True,
            cited_chunk_ids=["c1"],
            expected_chunk_ids=["c1"],
        )
    )
    mixed = compute_reward_breakdown(
        EvaluationInput(
            query_id="q-cit-mixed",
            answerable=True,
            abstained=False,
            answer_correct=True,
            cited_chunk_ids=["c1", "c_wrong"],
            expected_chunk_ids=["c1"],
        )
    )
    missing = compute_reward_breakdown(
        EvaluationInput(
            query_id="q-cit-missing",
            answerable=True,
            abstained=False,
            answer_correct=True,
            cited_chunk_ids=[],
            expected_chunk_ids=["c1"],
        )
    )
    all_wrong = compute_reward_breakdown(
        EvaluationInput(
            query_id="q-cit-wrong",
            answerable=True,
            abstained=False,
            answer_correct=True,
            cited_chunk_ids=["c_wrong"],
            expected_chunk_ids=["c1"],
        )
    )

    assert perfect > mixed.reward > missing.reward
    assert missing.citation_penalty == pytest.approx(0.20)
    assert missing.missing_chunk_ids == ("c1",)
    assert all_wrong.citation_penalty == pytest.approx(0.20)
    assert all_wrong.wrong_chunk_ids == ("c_wrong",)
    assert all_wrong.reward == pytest.approx(0.45)
    assert mixed.matched_chunk_ids == ("c1",)
    assert mixed.wrong_chunk_ids == ("c_wrong",)


def test_unnecessary_refusal_penalized_yet_preferred_over_hallucination():
    refusal = compute_reward_breakdown(
        EvaluationInput(
            query_id="q-refusal",
            answerable=True,
            abstained=True,
            cited_chunk_ids=[],
            expected_chunk_ids=["c1"],
            latency_ms=0.0,
        )
    )
    hallucination = compute_reward_breakdown(
        EvaluationInput(
            query_id="q-halluc",
            answerable=True,
            abstained=False,
            answer_correct=False,
            is_hallucination=True,
            cited_chunk_ids=[],
            expected_chunk_ids=["c1"],
            latency_ms=0.0,
        )
    )
    correct_missing_cit = compute_reward(
        EvaluationInput(
            query_id="q-ok-nocit",
            answerable=True,
            abstained=False,
            answer_correct=True,
            cited_chunk_ids=[],
            expected_chunk_ids=["c1"],
        )
    )

    assert refusal.unnecessary_refusal is True
    assert refusal.refusal_penalty == pytest.approx(0.25)
    assert refusal.reward == pytest.approx(0.15)
    assert hallucination.reward < refusal.reward < correct_missing_cit < 1.0


def test_latency_cost_is_continuous_and_capped():
    config = RewardConfig(latency_weight=0.10, max_latency_ms=2000.0)

    def score_with_latency(latency_ms: float) -> float:
        return compute_reward(
            EvaluationInput(
                query_id="q-lat",
                answerable=True,
                abstained=False,
                answer_correct=True,
                cited_chunk_ids=["c1"],
                expected_chunk_ids=["c1"],
                latency_ms=latency_ms,
            ),
            config=config,
        )

    r_zero = score_with_latency(0.0)
    r_half = score_with_latency(1000.0)
    r_cap = score_with_latency(2000.0)
    r_extreme = score_with_latency(60_000.0)

    assert r_zero == pytest.approx(1.0)
    assert r_half == pytest.approx(0.95)
    assert r_cap == pytest.approx(0.90)
    assert r_extreme == pytest.approx(r_cap)
    assert r_zero > r_half > r_cap


def test_reward_clamping_and_determinism():
    custom_cfg = RewardConfig(min_reward=-1.0, max_reward=1.0)
    hallucination = EvaluationInput(
        query_id="q-clamp",
        answerable=False,
        abstained=False,
        cited_chunk_ids=["bad"],
        expected_chunk_ids=[],
        latency_ms=5000.0,
    )
    b_custom = compute_reward_breakdown(hallucination, config=custom_cfg)
    assert b_custom.unclamped_reward == pytest.approx(-1.0)
    assert b_custom.reward == pytest.approx(-1.0)

    tight_cfg = RewardConfig(min_reward=0.1, max_reward=0.9)
    perfect = EvaluationInput(
        query_id="q-tight",
        answerable=True,
        abstained=False,
        answer_correct=True,
        cited_chunk_ids=["c1"],
        expected_chunk_ids=["c1"],
        latency_ms=0.0,
    )
    assert compute_reward(perfect, config=tight_cfg) == pytest.approx(0.9)
    assert compute_reward(hallucination, config=tight_cfg) == pytest.approx(0.1)

    # Determinism check across repeated invocations.
    results = [compute_reward(perfect) for _ in range(10)]
    assert all(val == results[0] for val in results)


def test_reward_validation_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        RewardConfig(max_latency_ms=0.0)
    with pytest.raises(ValueError):
        RewardConfig(min_reward=1.0, max_reward=1.0)
    with pytest.raises(ValueError):
        RewardConfig(latency_weight=-0.1)
    with pytest.raises(ValueError):
        RewardConfig(hallucination_penalty=math.nan)
    with pytest.raises(ValueError):
        EvaluationInput(query_id=" ", answerable=True, abstained=False)
    with pytest.raises(ValueError):
        EvaluationInput(query_id="q", answerable=True, abstained=False, latency_ms=-1.0)
    with pytest.raises(ValueError):
        EvaluationInput(query_id="q", answerable=True, abstained=False, answer_score=1.5)
    with pytest.raises(ValueError):
        EvaluationInput(query_id="q", answerable=True, abstained=False, selected_k=0)


def test_build_feedback_and_ucb_controller_integration(tmp_path):
    state_path = tmp_path / "bandit_state.json"
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=42,
        state_path=state_path,
    )

    action = controller.select_action()
    evaluation = EvaluationInput(
        query_id="train-scopes-search-order",
        answerable=True,
        abstained=False,
        answer_correct=True,
        cited_chunk_ids=["6fd025b9-2723-4614-9b56-b7fdedc04de5", "extra-wrong"],
        expected_chunk_ids=["6fd025b9-2723-4614-9b56-b7fdedc04de5"],
        latency_ms=400.0,
        selected_k=action,
    )

    feedback = build_feedback(evaluation, controller=controller)
    assert isinstance(feedback, LearnerFeedback)
    assert feedback.controller_updated is True
    assert feedback.selected_k == action
    assert feedback.matched_chunk_ids == ("6fd025b9-2723-4614-9b56-b7fdedc04de5",)
    assert feedback.wrong_chunk_ids == ("extra-wrong",)
    assert feedback.missing_chunk_ids == ()
    assert 0.0 <= feedback.reward <= 1.0
    assert feedback.normalized_reward == pytest.approx(feedback.reward)
    assert controller.total_decisions == 1
    assert controller.get_statistics()["pending_decisions"] == 0

    payload = feedback.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["query_id"] == "train-scopes-search-order"
    assert decoded["selected_k"] == action
    assert decoded["matched_chunk_ids"] == ["6fd025b9-2723-4614-9b56-b7fdedc04de5"]

    decision_log = controller.get_decision_log()
    assert len(decision_log) == 1
    assert decision_log[0]["reward"] == pytest.approx(feedback.reward)

    # Confirm persisted state reloads cleanly with recorded experience.
    reloaded = AdaptiveController(actions=[3, 5, 8], seed=42, state_path=state_path)
    assert reloaded.total_decisions == 1
    assert reloaded.bandit.get_average_reward(action) == pytest.approx(feedback.reward)


def test_build_feedback_with_normalized_negative_reward_bounds(tmp_path):
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=7,
        state_path=tmp_path / "norm_bandit.json",
        reward_bounds=(-1.0, 1.0),
        normalize_rewards=True,
    )
    reward_cfg = RewardConfig(min_reward=-1.0, max_reward=1.0)

    action = controller.select_action()
    evaluation = EvaluationInput(
        query_id="q-neg-bounds",
        answerable=False,
        abstained=False,
        cited_chunk_ids=["bad"],
        expected_chunk_ids=[],
        latency_ms=2000.0,
    )
    feedback = build_feedback(
        evaluation,
        controller=controller,
        selected_k=action,
        reward_config=reward_cfg,
    )

    assert feedback.reward == pytest.approx(-1.0)
    assert feedback.normalized_reward == pytest.approx(0.0)
    assert controller.bandit.get_average_reward(action) == pytest.approx(0.0)

    # Without a controller, build_feedback still computes diagnostics cleanly.
    standalone = build_feedback(evaluation, reward_config=reward_cfg)
    assert standalone.controller_updated is False
    assert standalone.reward == pytest.approx(-1.0)

    # Missing selected_k when controller is provided raises ValueError.
    with pytest.raises(ValueError, match="selected_k"):
        build_feedback(evaluation, controller=controller)


def test_ucb_bandit_converges_using_reward_feedback(tmp_path):
    controller = AdaptiveController(
        actions=[3, 5, 8],
        exploration_weight=1.0,
        seed=13,
        state_path=tmp_path / "converge.json",
    )

    for step in range(45):
        action = controller.select_action()
        # Simulate k=5 producing accurate answers & citations, while 3 misses and 8 is slower/noisier.
        if action == 5:
            ev = EvaluationInput(
                query_id=f"q-{step}",
                answerable=True,
                abstained=False,
                answer_correct=True,
                cited_chunk_ids=["c1"],
                expected_chunk_ids=["c1"],
                latency_ms=200.0,
            )
        elif action == 3:
            ev = EvaluationInput(
                query_id=f"q-{step}",
                answerable=True,
                abstained=True,
                cited_chunk_ids=[],
                expected_chunk_ids=["c1"],
                latency_ms=150.0,
            )
        else:
            ev = EvaluationInput(
                query_id=f"q-{step}",
                answerable=True,
                abstained=False,
                answer_correct=True,
                cited_chunk_ids=["c1", "noise1", "noise2"],
                expected_chunk_ids=["c1"],
                latency_ms=1800.0,
            )
        build_feedback(ev, controller=controller, selected_k=action)

    stats = controller.get_statistics()
    assert stats["selection_counts"]["5"] > stats["selection_counts"]["3"]
    assert stats["selection_counts"]["5"] > stats["selection_counts"]["8"]


def test_labelled_benchmark_is_valid_and_grounded_in_chunks():
    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    valid_chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    assert isinstance(benchmark, list)
    assert len(benchmark) >= 16

    ids = [entry["id"] for entry in benchmark]
    assert len(set(ids)) == len(ids)

    splits = {entry["split"] for entry in benchmark}
    assert splits == {"train", "held_out"}

    answerable_entries = [entry for entry in benchmark if entry["answerable"]]
    unanswerable_entries = [entry for entry in benchmark if not entry["answerable"]]
    assert len(answerable_entries) >= 10
    assert len(unanswerable_entries) >= 4

    for entry in benchmark:
        assert isinstance(entry["query"], str) and entry["query"].strip()
        assert isinstance(entry["answerable"], bool)
        assert isinstance(entry["expected_chunk_ids"], list)
        assert isinstance(entry["expected_keywords"], list)

        if entry["answerable"]:
            assert isinstance(entry["expected_answer"], str)
            assert entry["expected_answer"].strip()
            assert len(entry["expected_chunk_ids"]) >= 1
            for chunk_id in entry["expected_chunk_ids"]:
                assert chunk_id in valid_chunk_ids, (
                    f"{entry['id']} references unknown chunk_id {chunk_id}"
                )
        else:
            assert entry["expected_answer"] is None
            assert entry["expected_chunk_ids"] == []
            assert entry["expected_keywords"] == []
