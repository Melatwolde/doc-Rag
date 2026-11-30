"""Unit tests for the UCB1 adaptive retrieval learner."""

from __future__ import annotations

import json
import math

import pytest

from docurag.adaptive import (
    AdaptiveController,
    CorruptedStateError,
    InvalidActionError,
    InvalidRewardError,
    StateStore,
    StateVersionError,
    UCBBandit,
)


def _reward_for(action: int) -> float:
    return {3: 0.2, 5: 0.7, 8: 0.4}[action]


def test_initial_exploration_visits_every_action():
    bandit = UCBBandit(actions=[3, 5, 8], seed=42)
    selected = []

    for _ in range(3):
        action = bandit.select_action()
        selected.append(action)
        bandit.update(action, 0.5)

    assert set(selected) == {3, 5, 8}
    assert len(set(selected)) == 3
    assert bandit.total_decisions == 3
    assert all(bandit.get_count(action) == 1 for action in bandit.actions)

    next_selection = bandit.select_action_with_details()
    assert next_selection.mode != "initial_exploration"

    select_only = UCBBandit(actions=[3, 5, 8], seed=42)
    assert {select_only.select_action() for _ in range(3)} == {3, 5, 8}
    assert select_only.total_decisions == 3


def test_action_selection_uses_highest_ucb_score():
    bandit = UCBBandit(actions=[3, 5, 8], exploration_weight=1.0, seed=1)
    for action, reward in ((3, 0.2), (5, 0.8), (8, 0.5)):
        bandit.update(action, reward)

    scores = bandit.get_ucb_scores()
    assert all(score is not None for score in scores.values())
    assert scores[5] == max(scores.values())
    assert bandit.select_action() == 5


def test_reward_update_changes_count_cumulative_and_average():
    bandit = UCBBandit(actions=[3, 5, 8], seed=1)

    outcome = bandit.update(action=5, reward=0.8)
    assert outcome.raw == 0.8
    assert outcome.normalized == 0.8
    assert bandit.get_count(5) == 1
    assert bandit.get_cumulative_reward(5) == pytest.approx(0.8)
    assert bandit.get_average_reward(5) == pytest.approx(0.8)
    assert bandit.total_decisions == 1

    bandit.update(action=5, reward=0.4)
    assert bandit.get_count(5) == 2
    assert bandit.get_cumulative_reward(5) == pytest.approx(1.2)
    assert bandit.get_average_reward(5) == pytest.approx(0.6)
    assert bandit.total_decisions == 2


def test_exploration_bonus_favours_limited_observations():
    bandit = UCBBandit(actions=[3, 5, 8], exploration_weight=1.414, seed=2)
    for _ in range(10):
        bandit.update(3, 0.5)
        bandit.update(5, 0.5)
    bandit.update(8, 0.5)

    scores = bandit.get_ucb_scores()
    assert bandit.get_average_reward(3) == bandit.get_average_reward(8)
    assert scores[8] is not None and scores[3] is not None
    assert scores[8] > scores[3]
    assert scores[8] > scores[5]
    assert bandit.select_action() == 8


def test_exploitation_favours_consistently_high_rewards():
    bandit = UCBBandit(actions=[3, 5, 8], exploration_weight=1.0, seed=3)

    for _ in range(200):
        action = bandit.select_action()
        bandit.update(action, 1.0 if action == 8 else 0.0)

    counts = {action: bandit.get_count(action) for action in bandit.actions}
    assert counts[8] > counts[3]
    assert counts[8] > counts[5]
    assert counts[8] > 100
    assert bandit.get_average_reward(8) == pytest.approx(1.0)


def test_reproducibility_with_same_seed_and_feedback():
    def run(seed: int) -> tuple[list[int], dict]:
        bandit = UCBBandit(actions=[3, 5, 8], seed=seed)
        actions = []
        for _ in range(60):
            action = bandit.select_action()
            actions.append(action)
            bandit.update(action, _reward_for(action))
        return actions, bandit.get_statistics()

    first_actions, first_stats = run(42)
    second_actions, second_stats = run(42)
    assert first_actions == second_actions
    assert first_stats == second_stats

    other_actions, _ = run(43)
    assert len(other_actions) == len(first_actions)

    for seed in (1, 2, 3):
        assert run(seed)[0] == run(seed)[0]


def test_state_persistence_restores_statistics(tmp_path):
    store = StateStore(tmp_path / "bandit_state.json")
    bandit = UCBBandit(actions=[3, 5, 8], seed=7)
    for action, reward in ((3, 0.1), (5, 0.6), (8, 0.9), (5, 0.7)):
        bandit.update(action, reward)

    store.save(bandit.to_state())
    loaded = store.load()
    assert loaded is not None
    restored = UCBBandit.from_state(loaded)

    assert restored.get_statistics() == bandit.get_statistics()
    assert restored.select_action_with_details() == bandit.select_action_with_details()

    pending_bandit = UCBBandit(actions=[3, 5, 8], seed=7)
    pending_action = pending_bandit.select_action()
    store.save(pending_bandit.to_state())
    pending_loaded = store.load()
    assert pending_loaded is not None
    pending_restored = UCBBandit.from_state(pending_loaded)
    pending_restored.update(pending_action, 0.5)
    assert pending_restored.get_count(pending_action) == 1


def test_controller_persists_and_reloads_learning(tmp_path):
    state_path = tmp_path / "controller_state.json"
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=9,
        state_path=state_path,
    )
    for _ in range(6):
        action = controller.select_action()
        controller.record_feedback(action, 0.5)

    expected = controller.bandit.get_statistics()
    reloaded = AdaptiveController(
        actions=[3, 5, 8],
        seed=9,
        state_path=state_path,
    )

    assert reloaded.total_decisions == 6
    assert reloaded.bandit.get_statistics() == expected
    assert state_path.exists()


def test_state_recovery_for_missing_malformed_and_incompatible_files(tmp_path):
    missing_store = StateStore(tmp_path / "missing.json")
    assert missing_store.load() is None

    malformed_path = tmp_path / "malformed.json"
    malformed_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CorruptedStateError):
        StateStore(malformed_path).load()

    bandit = UCBBandit(actions=[3, 5, 8], seed=4)
    bandit.update(3, 0.5)
    valid_payload = bandit.to_state().to_dict()

    incompatible_path = tmp_path / "incompatible.json"
    incompatible_payload = dict(valid_payload)
    incompatible_payload["version"] = 999
    incompatible_path.write_text(json.dumps(incompatible_payload), encoding="utf-8")
    with pytest.raises(StateVersionError):
        StateStore(incompatible_path).load()

    corrupted_path = tmp_path / "corrupted.json"
    corrupted_payload = dict(valid_payload)
    corrupted_payload["counts"] = {"3": 2, "5": 0, "8": 0}
    corrupted_path.write_text(json.dumps(corrupted_payload), encoding="utf-8")
    with pytest.raises(CorruptedStateError):
        StateStore(corrupted_path).load()

    preserved_path = tmp_path / "preserved.json"
    preserved_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CorruptedStateError):
        AdaptiveController(state_path=preserved_path)
    assert preserved_path.read_text(encoding="utf-8") == "{not valid json"


def test_invalid_actions_and_rewards_are_rejected():
    bandit = UCBBandit(actions=[3, 5, 8], seed=1)

    with pytest.raises(InvalidActionError):
        bandit.update(4, 0.5)
    with pytest.raises(InvalidActionError):
        bandit.get_count(4)

    for reward in (math.nan, math.inf, -math.inf, -0.1, 1.1):
        with pytest.raises(InvalidRewardError):
            bandit.update(3, reward)
    assert bandit.total_decisions == 0

    with pytest.raises(ValueError):
        UCBBandit(actions=[])
    with pytest.raises(InvalidActionError):
        UCBBandit(actions=[3, 3])
    with pytest.raises(InvalidActionError):
        UCBBandit(actions=[0, 3, 5])
    with pytest.raises(ValueError):
        UCBBandit(exploration_weight=-1.0)
    with pytest.raises(ValueError):
        UCBBandit(exploration_weight=math.nan)
    with pytest.raises(ValueError):
        UCBBandit(reward_bounds=(0.0, 100.0))


def test_reward_normalization_tracks_raw_and_normalized_values():
    bandit = UCBBandit(
        actions=[3, 5, 8],
        seed=1,
        reward_bounds=(0.0, 100.0),
        normalize_rewards=True,
    )

    outcome = bandit.update(3, 50.0)
    assert outcome.raw == 50.0
    assert outcome.normalized == pytest.approx(0.5)
    assert bandit.get_average_reward(3) == pytest.approx(0.5)

    statistics = bandit.get_statistics()
    assert statistics["cumulative_raw_rewards"]["3"] == pytest.approx(50.0)
    assert statistics["cumulative_rewards"]["3"] == pytest.approx(0.5)
    assert statistics["average_raw_rewards"]["3"] == pytest.approx(50.0)

    with pytest.raises(InvalidRewardError):
        bandit.update(3, 100.1)
    assert bandit.get_count(3) == 1


def test_controller_decision_log_records_selection_and_feedback(tmp_path):
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=5,
        state_path=tmp_path / "decision_log.json",
    )

    action = controller.select_action()
    log = controller.get_decision_log()
    assert len(log) == 1
    assert log[0]["decision"] == 1
    assert log[0]["action"] == action
    assert log[0]["mode"] == "initial_exploration"
    assert log[0]["reward"] is None
    assert set(log[0]["ucb_scores"]) == {"3", "5", "8"}
    assert set(log[0]["average_rewards"]) == {"3", "5", "8"}
    assert set(log[0]["selection_counts"]) == {"3", "5", "8"}

    controller.record_feedback(action, 0.85)
    log = controller.get_decision_log()
    assert log[0]["reward"] == pytest.approx(0.85)
    assert log[0]["raw_reward"] == pytest.approx(0.85)
    assert log[0]["normalized_reward"] == pytest.approx(0.85)
    assert controller.get_statistics()["pending_decisions"] == 0


def test_long_running_learning_survives_restart(tmp_path):
    state_path = tmp_path / "long_running.json"
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=11,
        state_path=state_path,
    )

    for _ in range(150):
        action = controller.select_action()
        controller.record_feedback(action, _reward_for(action))

    assert controller.total_decisions == 150
    persisted_stats = controller.bandit.get_statistics()

    restarted = AdaptiveController(
        actions=[3, 5, 8],
        seed=11,
        state_path=state_path,
    )
    assert restarted.total_decisions == 150
    assert restarted.bandit.get_statistics() == persisted_stats

    for _ in range(150):
        action = restarted.select_action()
        restarted.record_feedback(action, _reward_for(action))

    assert restarted.total_decisions == 300
    statistics = restarted.get_statistics()
    assert sum(statistics["selection_counts"].values()) == 300
    assert all(
        statistics["selection_counts"][str(action)] > 0 for action in (3, 5, 8)
    )
    assert all(
        0.0 <= statistics["average_rewards"][str(action)] <= 1.0
        for action in (3, 5, 8)
    )

    again = AdaptiveController(
        actions=[3, 5, 8],
        seed=11,
        state_path=state_path,
    )
    assert again.total_decisions == 300
