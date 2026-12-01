import json
from pathlib import Path
from src.docurag.adaptive.integrator import AdaptiveRAGPipeline
from src.docurag.adaptive.logger import AdaptiveDecisionLogger


class DummyController:
    def __init__(self, action_to_pick: int = 5):
        self.action_to_pick = action_to_pick
        self.updates = []

    def select_action(self) -> int:
        return self.action_to_pick

    def update(self, action: int, reward: float) -> None:
        self.updates.append((action, reward))


def fake_retriever(query: str, top_k: int) -> list:
    return [
        {"chunk_id": f"chunk_{i}", "text": f"Passage {i} for {query}"}
        for i in range(top_k)
    ]


def fake_reranker(query: str, candidates: list, top_k: int) -> list:
    return candidates[:top_k]


def fake_generator(query: str, chunks: list) -> dict:
    return {
        "answer": f"Grounded answer using {len(chunks)} chunks.",
        "citations": [c["chunk_id"] for c in chunks],
    }


def fake_abstention_nli(query: str, answer: str, chunks: list) -> dict:
    if not chunks:
        return {"final_answer": "I don't know.", "abstained": True, "nli_passed": True}
    return {"final_answer": answer, "abstained": False, "nli_passed": True}


def fake_reward(result: dict, ground_truth: dict) -> float:
    return 1.0 if not result["abstained"] and result["nli_passed"] else -1.0


def test_dynamic_k_propagation_and_training_update(tmp_path: Path):
    log_file = tmp_path / "decisions.jsonl"
    logger = AdaptiveDecisionLogger(log_path=str(log_file))
    controller = DummyController(action_to_pick=8)

    pipeline = AdaptiveRAGPipeline(
        controller=controller,
        retriever_fn=fake_retriever,
        reranker_fn=fake_reranker,
        generator_fn=fake_generator,
        abstention_nli_fn=fake_abstention_nli,
        reward_fn=fake_reward,
        logger=logger,
    )

    output = pipeline.run(
        query="How do I refresh an expired JWT token?",
        ground_truth={"answerable": True, "expected_chunks": ["chunk_0"]},
        train=True,
    )

    assert output["selected_k"] == 8
    assert len(output["retrieved_chunks"]) == 8
    assert output["abstained"] is False
    assert output["nli_passed"] is True
    assert output["latency_ms"] >= 0
    assert output["reward"] == 1.0
    assert controller.updates == [(8, 1.0)]

    # Verify JSONL log was written with all required fields
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["selected_k"] == 8
    assert len(logged["retrieved_chunk_ids"]) == 8
    assert logged["reward"] == 1.0


def test_inference_mode_skips_controller_update(tmp_path: Path):
    log_file = tmp_path / "inference.jsonl"
    logger = AdaptiveDecisionLogger(log_path=str(log_file))
    controller = DummyController(action_to_pick=3)

    pipeline = AdaptiveRAGPipeline(
        controller=controller,
        retriever_fn=fake_retriever,
        reranker_fn=fake_reranker,
        generator_fn=fake_generator,
        abstention_nli_fn=fake_abstention_nli,
        reward_fn=fake_reward,
        logger=logger,
    )

    output = pipeline.run(
        query="What is the default port?",
        ground_truth={"answerable": True},
        train=False,
    )

    assert output["selected_k"] == 3
    assert len(output["retrieved_chunk_ids"]) == 3
    assert controller.updates == []