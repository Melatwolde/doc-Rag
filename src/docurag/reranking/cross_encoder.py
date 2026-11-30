from typing import Any

from sentence_transformers import CrossEncoder
from docurag.retrieval.result import SearchResult


class RerankedPassage(SearchResult):
    def __init__(
        self,
        passage: Any,
        text: str,
        score: float,
        source_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(chunk_id=source_id, content=text, score=score, metadata=metadata)
        self.passage = passage
        self.text = text
        self.source_id = source_id


class CrossEncoderReranker:
    """Score retrieved passages against a query and return the top results."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.model = CrossEncoder(model_name)
        self.top_k = top_k

    @staticmethod
    def _get_text(passage: Any) -> str:
        if isinstance(passage, dict):
            value = (
                passage.get("text")
                or passage.get("content")
                or passage.get("page_content")
                or ""
            )
        else:
            value = (
                getattr(passage, "text", None)
                or getattr(passage, "content", None)
                or getattr(passage, "page_content", None)
                or ""
            )
        return str(value)

    @staticmethod
    def _get_source_id(passage: Any, fallback: int) -> str:
        if isinstance(passage, dict):
            value = passage.get("chunk_id", passage.get("id", fallback))
        else:
            value = getattr(passage, "chunk_id", getattr(passage, "id", fallback))
        return str(value if value is not None else fallback)

    @staticmethod
    def _get_metadata(passage: Any) -> dict[str, Any]:
        if isinstance(passage, dict):
            metadata = passage.get("metadata", {})
        else:
            metadata = getattr(passage, "metadata", {})
        return dict(metadata) if isinstance(metadata, dict) else {}

    def rerank(
        self,
        query: str,
        passages: list[Any],
        top_k: int | None = None,
    ) -> list[RerankedPassage]:
        """Return the highest-scoring passages, preserving original passage data."""
        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be at least 1")
        if not query.strip() or not passages:
            return []

        valid_items = []
        pairs = []

        for original_rank, passage in enumerate(passages, start=1):
            passage_text = self._get_text(passage)
            if passage_text.strip():
                valid_items.append((passage, original_rank))
                pairs.append((query, passage_text))

        if not pairs:
            return []

        scores = self.model.predict(pairs)

        ranked = [
            RerankedPassage(
                passage=passage,
                text=self._get_text(passage),
                score=float(score),
                source_id=self._get_source_id(passage, original_rank - 1),
                metadata={
                    **self._get_metadata(passage),
                    "cross_encoder_score": float(score),
                    "pre_rerank_rank": original_rank,
                },
            )
            for (passage, original_rank), score in zip(valid_items, scores)
        ]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:limit]
