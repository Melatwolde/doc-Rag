"""src/docurag/pipeline.py

End-to-end integration module for the DocuRAG system.
Combines:
- Hybrid Search (Herm & Melat via HybridRetriever)
- Cross-Encoder Reranking & LLM Generation (Lyd)
- Abstention Guardrails & Confidence Calibration (Elbi)
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict

from docurag.evaluation.abstention import AbstentionEngine

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "with",
}


def _evidence_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", text.lower())
        if term not in _STOP_WORDS
    }


class HybridRAGPipeline:
    def __init__(
        self,
        chunks_path: str | Path = "data/processed/chunks.json",
        confidence_threshold: float = 0.45,
        top_k_retrieve: int = 10,
        top_k_rerank: int = 3,
        hybrid_retriever: Any | None = None,
        cross_encoder_reranker: Any | None = None,
        use_cross_encoder: bool = True,
        adaptive_controller: Any | None = None,
        candidate_pool_k: int | None = None,
        generator: Any | None = None,
        audit_fn: Any | None = None,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        if top_k_retrieve < 1 or top_k_rerank < 1:
            raise ValueError("top_k_retrieve and top_k_rerank must be at least 1")
        self.top_k_retrieve = top_k_retrieve
        self.top_k_rerank = top_k_rerank
        self.adaptive_controller = adaptive_controller
        self.candidate_pool_k = max(candidate_pool_k or top_k_retrieve, 8)
        self.generator = generator
        self.audit_fn = audit_fn

        if hybrid_retriever is None:
            from docurag.retrieval.hybrid_search import HybridRetriever

            hybrid_retriever = HybridRetriever.from_json(self.chunks_path)
        self.hybrid_retriever = hybrid_retriever
        if use_cross_encoder and cross_encoder_reranker is None:
            from docurag.reranking.cross_encoder import CrossEncoderReranker

            cross_encoder_reranker = CrossEncoderReranker()
        if not use_cross_encoder and cross_encoder_reranker is not None:
            raise ValueError("cross_encoder_reranker cannot be set when use_cross_encoder is False")
        self.cross_encoder_reranker = cross_encoder_reranker
        self.abstention_engine = AbstentionEngine(confidence_threshold=confidence_threshold)

    def run(
        self,
        query: str,
        *,
        ground_truth: Dict[str, Any] | None = None,
        train: bool = False,
    ) -> Dict[str, Any]:
        """Execute the complete RAG pipeline for a given user query."""
        started_at = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        selected_k = (
            int(self.adaptive_controller.select_action())
            if self.adaptive_controller is not None
            else self.top_k_rerank
        )
        if selected_k < 1:
            raise ValueError("selected retrieval depth must be positive")
        retrieve_started = time.perf_counter()
        retrieve_k = (
            max(self.candidate_pool_k, selected_k)
            if self.adaptive_controller is not None
            else self.top_k_retrieve
        )
        retrieved_results = self.hybrid_retriever.retrieve(query, top_k=retrieve_k)
        retrieval_latency_ms = (time.perf_counter() - retrieve_started) * 1000
        candidate_by_id: Dict[str, Dict[str, Any]] = {}
        usable_results = []
        query_terms = _evidence_terms(query)
        for result in retrieved_results:
            if not result.content or not result.content.strip():
                continue
            metadata = dict(result.metadata)
            metadata["query_token_count"] = len(query_terms)
            metadata["lexical_confidence"] = (
                len(query_terms.intersection(_evidence_terms(result.content))) / len(query_terms)
                if query_terms
                else 0.0
            )
            candidate_by_id[result.chunk_id] = {
                "chunk_id": result.chunk_id,
                "doc_id": metadata.get("doc_id"),
                "content": result.content,
                "section_title": metadata.get("section_title"),
                "score": result.score,
                "confidence_score": self.abstention_engine.confidence_score(
                    {"score": result.score, "metadata": metadata}
                ),
                "metadata": metadata,
            }
            usable_results.append(result)

        rerank_started = time.perf_counter()
        final_context_k = selected_k if self.adaptive_controller is not None else self.top_k_rerank
        if self.cross_encoder_reranker is not None and usable_results:
            ranked_results = self.cross_encoder_reranker.rerank(
                query,
                usable_results,
                top_k=final_context_k,
            )
            reranked_passages = []
            for result in ranked_results:
                passage = candidate_by_id[result.chunk_id].copy()
                passage["score"] = result.score
                passage["metadata"] = {**passage["metadata"], **result.metadata}
                reranked_passages.append(passage)
        else:
            reranked_passages = sorted(
                candidate_by_id.values(),
                key=lambda passage: self.abstention_engine.confidence_score(passage),
                reverse=True,
            )[:final_context_k]

        reranking_latency_ms = (time.perf_counter() - rerank_started) * 1000

        is_abstaining, abstention_reason = self.abstention_engine.evaluate_answerability(reranked_passages)

        if is_abstaining:
            result = {
                "query": query,
                "is_abstaining": True,
                "abstention_reason": abstention_reason,
                "answer": "I'm sorry, but the documentation does not contain sufficient verified evidence to answer your question.",
                "citations": [],
                "retrieved_chunks": retrieved_results,
                "reranked_chunks": reranked_passages,
                "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "selected_k": selected_k,
                "actual_context_count": len(reranked_passages),
                "retrieval_latency_ms": retrieval_latency_ms,
                "reranking_latency_ms": reranking_latency_ms,
                "generation_latency_ms": 0.0,
                "audit_latency_ms": 0.0,
            }
            return self._apply_feedback(result, ground_truth, train)

        citations = []
        for chunk in reranked_passages:
            metadata = chunk.get("metadata", {})
            citations.append({
                "chunk_id": chunk["chunk_id"],
                "section_title": chunk.get("section_title") or metadata.get("section_title"),
                "source_url": metadata.get("source_url"),
                "heading_path": metadata.get("heading_path"),
                "line_start": metadata.get("line_start"),
                "line_end": metadata.get("line_end"),
            })
        generation_started = time.perf_counter()
        if self.generator is not None:
            generated = self.generator.generate(query, reranked_passages)
            answer_text = generated["answer"]
            citation_ids = list(generated.get("citations", []))
            citations = [citation for citation in citations if citation["chunk_id"] in citation_ids]
        else:
            answer_parts = []
            for passage in reranked_passages:
                section_title = passage.get("section_title") or "Documentation"
                answer_parts.append(
                    f"**{section_title}** (Chunk `{passage['chunk_id']}`): "
                    f"{passage['content'].strip()}"
                )
            answer_text = "Based on the retrieved documentation:\n\n" + "\n\n".join(answer_parts)
        generation_latency_ms = (time.perf_counter() - generation_started) * 1000
        audit_started = time.perf_counter()
        audit = self.audit_fn(query, answer_text, reranked_passages) if self.audit_fn else {}
        audit_latency_ms = (time.perf_counter() - audit_started) * 1000

        result = {
            "query": query,
            "is_abstaining": bool(audit.get("abstained", False)),
            "abstention_reason": None,
            "answer": audit.get("final_answer", answer_text),
            "citations": citations,
            "retrieved_chunks": retrieved_results,
            "reranked_chunks": reranked_passages,
            "latency_ms": round((time.perf_counter() - started_at) * 1000, 2),
            "selected_k": selected_k,
            "actual_context_count": len(reranked_passages),
            "nli_passed": bool(audit.get("nli_passed", True)),
            "retrieval_latency_ms": retrieval_latency_ms,
            "reranking_latency_ms": reranking_latency_ms,
            "generation_latency_ms": generation_latency_ms,
            "audit_latency_ms": audit_latency_ms,
        }
        return self._apply_feedback(result, ground_truth, train)

    def _apply_feedback(
        self, result: Dict[str, Any], ground_truth: Dict[str, Any] | None, train: bool
    ) -> Dict[str, Any]:
        """Score labelled training outcomes using the sole production reward API."""
        result["reward"] = None
        if self.adaptive_controller is None or ground_truth is None:
            return result
        from docurag.adaptive import EvaluationInput, build_feedback

        expected = tuple(ground_truth.get("expected_chunk_ids", ground_truth.get("relevant_chunk_ids", [])))
        answerable = bool(ground_truth.get("answerable", ground_truth.get("is_answerable", bool(expected))))
        expected_keywords = ground_truth.get("expected_keywords", [])
        answer = str(result["answer"]).casefold()
        answer_correct = bool(not expected_keywords or all(str(word).casefold() in answer for word in expected_keywords))
        cited = tuple(str(c["chunk_id"]) for c in result["citations"])
        evaluation = EvaluationInput(
            query_id=str(ground_truth.get("id", result["query"])), answerable=answerable,
            abstained=bool(result["is_abstaining"]), answer_correct=answer_correct,
            is_hallucination=not bool(result.get("nli_passed", True)), cited_chunk_ids=cited,
            expected_chunk_ids=expected, latency_ms=float(result["latency_ms"]),
            selected_k=int(result["selected_k"]),
        )
        feedback = build_feedback(
            evaluation, controller=self.adaptive_controller if train else None
        )
        result["reward"] = feedback.reward
        result["feedback"] = feedback.to_dict()
        return result
