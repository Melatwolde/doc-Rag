import time
from typing import Any, Callable, Dict, Optional
from src.docurag.adaptive.logger import AdaptiveDecisionLogger


class AdaptiveRAGPipeline:
    def __init__(
        self,
        controller: Any,
        retriever_fn: Callable[[str, int], list],
        reranker_fn: Callable[[str, list, int], list],
        generator_fn: Callable[[str, list], Dict[str, Any]],
        abstention_nli_fn: Callable[[str, str, list], Dict[str, Any]],
        reward_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], float]] = None,
        logger: Optional[AdaptiveDecisionLogger] = None,
    ):
        self.controller = controller
        self.retriever_fn = retriever_fn
        self.reranker_fn = reranker_fn
        self.generator_fn = generator_fn
        self.abstention_nli_fn = abstention_nli_fn
        self.reward_fn = reward_fn
        self.logger = logger or AdaptiveDecisionLogger()

    def run(
        self,
        query: str,
        ground_truth: Optional[Dict[str, Any]] = None,
        train: bool = False,
    ) -> Dict[str, Any]:
        # 1. UCB controller picks k in {3, 5, 8}
        selected_k = int(self.controller.select_action())

        start_time = time.perf_counter()

        # 2. Hybrid retrieval & Cross-Encoder reranking with dynamic top_k
        candidates = self.retriever_fn(query, selected_k)
        reranked_chunks = self.reranker_fn(query, candidates, selected_k)

        # 3. Generation, abstention, and NLI audit
        gen_output = self.generator_fn(query, reranked_chunks)
        audit_output = self.abstention_nli_fn(
            query, gen_output.get("answer", ""), reranked_chunks
        )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        chunk_ids = [
            c.get("chunk_id") or c.get("id") or str(i)
            for i, c in enumerate(reranked_chunks)
        ]

        result = {
            "query": query,
            "selected_k": selected_k,
            "retrieved_chunks": reranked_chunks,
            "retrieved_chunk_ids": chunk_ids,
            "response": audit_output.get("final_answer", gen_output.get("answer", "")),
            "citations": gen_output.get("citations", []),
            "abstained": bool(audit_output.get("abstained", False)),
            "nli_passed": bool(audit_output.get("nli_passed", True)),
            "latency_ms": latency_ms,
        }

        # 4. Compute reward & update UCB learner if training
        reward = None
        if self.reward_fn is not None and ground_truth is not None:
            reward = float(self.reward_fn(result, ground_truth))
            if train:
                # ``record_feedback`` is canonical for AdaptiveController.
                # Retain ``update`` solely for lightweight legacy controller
                # adapters used by external callers.
                record_feedback = getattr(self.controller, "record_feedback", None)
                if callable(record_feedback):
                    record_feedback(selected_k, reward)
                else:
                    self.controller.update(selected_k, reward)

        result["reward"] = reward

        # 5. Record decision, docs, response, latency, and reward
        self.logger.log(
            query=query,
            selected_k=selected_k,
            retrieved_chunk_ids=chunk_ids,
            response=result["response"],
            abstained=result["abstained"],
            nli_passed=result["nli_passed"],
            latency_ms=latency_ms,
            reward=reward,
        )

        return result
