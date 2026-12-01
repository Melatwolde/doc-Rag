
"""Documentation-grounded answer generation for DocuRAG."""

from __future__ import annotations

import json
import logging
import os
import re

from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GenerationResult(dict):
    """Supports both dictionary access and attribute access."""

    def __init__(
        self,
        status: str,
        answer: str,
        citations: Optional[list[str]] = None,
        citation_validation: Optional[dict] = None,
    ):
        super().__init__(
            status=status,
            answer=answer,
            citations=citations or [],
            citation_validation=citation_validation,
            is_grounded=status == "answered",
        )

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _get(obj: Any, *names: str, default=None):
    """Read a field from dictionaries or objects."""
    for name in names:
        if isinstance(obj, Mapping) and name in obj:
            return obj[name]

        value = getattr(obj, name, None)
        if value is not None:
            return value

    return default


def _passage_id(passage: Any) -> Optional[str]:
    """Extract the original source/chunk identifier."""
    metadata = _get(passage, "metadata", default={}) or {}

    value = _get(
        passage,
        "source_id",
        "chunk_id",
        "id",
        "document_id",
        "passage_id",
        default=None,
    )

    if value is None and isinstance(metadata, Mapping):
        value = (
            metadata.get("source_id")
            or metadata.get("chunk_id")
            or metadata.get("id")
        )

    return str(value).strip() if value is not None else None


def _passage_text(passage: Any) -> str:
    """Extract text from a retrieved passage."""
    if isinstance(passage, str):
        return passage.strip()

    value = _get(
        passage,
        "text",
        "content",
        "page_content",
        "chunk_text",
        "body",
        default="",
    )

    return str(value).strip() if value else ""


def _passage_list(passages: Any) -> list:
    """Normalize retrieval results."""
    if passages is None:
        return []

    if isinstance(passages, Mapping):
        if "documents" in passages:
            docs = passages.get("documents") or []
            ids = passages.get("ids") or []

            if docs and isinstance(docs[0], list):
                docs = docs[0]

            if ids and isinstance(ids[0], list):
                ids = ids[0]

            return [
                {
                    "source_id": ids[i] if i < len(ids) else None,
                    "text": text,
                }
                for i, text in enumerate(docs)
            ]

        return [passages]

    return list(passages)


def _build_context(passages: Any):
    """Build labelled context and map S1, S2, etc. to real chunk IDs."""
    sections = []
    reference_map = {}

    for passage in _passage_list(passages):
        text = _passage_text(passage)

        if not text:
            continue

        source_id = _passage_id(passage)

        # Use a stable reference even if source metadata is absent.
        reference = f"S{len(sections) + 1}"

        reference_map[reference] = source_id

        sections.append(
            f"[{reference}]\n"
            f"Source ID: {source_id or 'unknown'}\n"
            f"{text}"
        )

    return "\n\n---\n\n".join(sections), reference_map


def _validate_citations(
    answer: Any,
    retrieved_passages: Any,
    require_citations: bool = True,
) -> dict:
    """Return detailed citation-validation information."""
    passages = [
        p for p in _passage_list(retrieved_passages)
        if _passage_text(p)
    ]

    reference_map = {
        f"S{i + 1}": _passage_id(p)
        for i, p in enumerate(passages)
    }

    available = {
        value for value in reference_map.values() if value
    }

    if isinstance(answer, Mapping):
        text = str(answer.get("answer", ""))
        supplied = answer.get("citations", [])
    else:
        text = str(answer)
        supplied = []

    references = re.findall(
        r"\[(S\d+)\]",
        text,
        flags=re.IGNORECASE,
    )

    direct_ids = re.findall(
        r"\[(?:Doc\s+)?([A-Za-z0-9][A-Za-z0-9_.:/-]*)\]",
        text,
    )

    ordinal_citations = {
        str(index): f"S{index}"
        for index in range(1, len(passages) + 1)
    }

    cited = []
    for citation in supplied if isinstance(supplied, list) else []:
        reference = ordinal_citations.get(str(citation))
        cited_id = reference_map.get(reference) if reference else str(citation)
        if cited_id:
            cited.append(cited_id)

    for reference in references:
        cited_id = reference_map.get(reference.upper())
        if cited_id:
            cited.append(cited_id)

    for value in direct_ids:
        if value not in references and value in available:
            cited.append(value)

    cited = list(dict.fromkeys(cited))

    valid = [cid for cid in cited if cid in available]
    invalid = [cid for cid in cited if cid not in available]

    missing = require_citations and not cited

    return {
        "is_valid": not invalid and not missing,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "available_citations": sorted(available),
        "missing_citations": missing,
    }


def validate_citations(
    answer: Any,
    retrieved_passages: Any,
    require_citations: bool = True,
) -> bool:
    """Return whether an answer's citations are supported by retrieved passages."""
    return _validate_citations(
        answer,
        retrieved_passages,
        require_citations=require_citations,
    )["is_valid"]


def _parse_json_response(content: str) -> Optional[dict]:
    """Parse structured LLM responses when JSON is returned."""
    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    if payload.get("status") not in {"answered", "abstain"}:
        return None

    if not isinstance(payload.get("answer"), str):
        return None

    citations = payload.get("citations", [])

    if not isinstance(citations, list):
        return None

    return {
        "status": payload["status"],
        "answer": payload["answer"].strip(),
        "citations": citations,
    }


class RAGGenerator:
    """Generate documentation-grounded answers.

    Accepts either:
      - An injected callable: RAGGenerator(fake_llm)
      - A Groq client: RAGGenerator(client=groq_client)
      - No client, using GROQ_API_KEY from the environment.
    """

    def __init__(
        self,
        llm=None,
        *,
        client=None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
        api_key: Optional[str] = None,
    ):
        self.llm = llm if callable(llm) else None

        if client is not None:
            self.client = client
        elif llm is not None and not callable(llm):
            self.client = llm
        else:
            self.client = None

        self.model = (
            model
            or os.getenv("GROQ_MODEL")
            or DEFAULT_MODEL
        )

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

    def _get_client(self):
        """Initialize Groq only when needed."""
        if self.client is not None:
            return self.client

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured."
            )

        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError(
                "Install Groq using: pip install groq"
            ) from exc

        self.client = Groq(api_key=self.api_key)
        return self.client

    def _build_prompt(self, question: str, context: str) -> str:
        """Build a prompt for an injected callable LLM."""
        return f"""
You are DocuRAG, a technical documentation assistant.

Answer ONLY using the supplied documentation.

Rules:
1. Never invent technical information.
2. Cite supporting passages using their references,
   such as [S1] or [S2].
3. Do not fabricate citations.
4. If evidence is insufficient, abstain.
5. Be concise and accurate.

DOCUMENTATION:
{context}

QUESTION:
{question}

Provide a grounded answer with citations.
"""

    def _call_groq(self, question: str, context: str) -> str:
        """Generate using Groq."""
        client = self._get_client()

        system_prompt = (
            "You are DocuRAG. Answer exclusively using the "
            "supplied documentation. Do not invent facts. "
            "Use source references such as [S1]. Abstain "
            "when evidence is insufficient."
        )

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": self._build_prompt(question, context),
                },
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return response.choices[0].message.content

    def generate(
        self,
        question: str,
        passages: Any = None,
        *,
        retrieved_passages: Any = None,
    ) -> GenerationResult:
        """Generate an answer and validate its citations."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")

        if retrieved_passages is not None:
            passages = retrieved_passages

        passage_items = _passage_list(passages)

        context, reference_map = _build_context(passage_items)

        # Empty context: never call the LLM.
        if not context.strip():
            return GenerationResult(
                status="abstain",
                answer="I couldn't find sufficient documentation to answer this question.",
                citations=[],
            )

        prompt = self._build_prompt(question.strip(), context)

        # Support injected callable LLMs for testing and custom providers.
        if self.llm is not None:
            raw_response = self.llm(prompt)
        else:
            raw_response = self._call_groq(
                question.strip(),
                context,
            )

        if not isinstance(raw_response, str):
            raise TypeError("The LLM must return a string response.")

        if not raw_response.strip():
            raise ValueError("The LLM returned an empty response.")

        structured = _parse_json_response(raw_response)

        if structured is not None:
            if structured["status"] == "abstain":
                return GenerationResult(
                    status="abstain",
                    answer=structured["answer"],
                    citations=[],
                )

            answer = structured["answer"]
            supplied_citations = structured["citations"]

        else:
            # Supports normal text responses such as:
            # Python is a programming language [S1].
            answer = raw_response.strip()
            supplied_citations = []

        candidate = {
            "answer": answer,
            "citations": supplied_citations,
        }

        citation_check = _validate_citations(
            candidate,
            passage_items,
            require_citations=True,
        )

        if not citation_check["is_valid"]:
            return GenerationResult(
                status="abstain",
                answer=(
                    "I couldn't provide a verifiable answer because "
                    "the generated citations could not be matched "
                    "to retrieved documentation."
                ),
                citations=[],
                citation_validation=citation_check,
            )

        citation_numbers = [
            str(index)
            for index, passage in enumerate(passage_items, start=1)
            if _passage_id(passage) in citation_check["valid_citations"]
        ]

        return GenerationResult(
            status="answered",
            answer=answer,
            citations=citation_numbers,
            citation_validation=citation_check,
        )

    def generate_answer(self, question: str, passages: Any = None):
        return self.generate(question, passages)

    def __call__(self, question: str, passages: Any = None):
        return self.generate(question, passages)
