"""Reward-hacking and reliability experiments for DocuRAG.

Run from the repository root:
    python reward_hacking.py
    python reward_hacking.py --threshold 0.45 --max-retrieval 20

The script uses the project's held-out adaptive benchmark and existing RAG
pipeline. It writes CSV results, SVG charts, and a Markdown analysis report to
data/evaluation/reward_hacking/.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BENCHMARK = ROOT / "data" / "benchmark" / "labelled_benchmark.json"
OUTPUT = ROOT / "data" / "evaluation" / "reward_hacking"
ABSTENTION_TEXT = (
    "I'm sorry, but the documentation does not contain sufficient verified "
    "evidence to answer your question."
)


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Load and validate the held-out benchmark cases."""
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise ValueError("Benchmark must be a JSON list.")
    held_out = [case for case in cases if case.get("split") == "held_out"]
    if not held_out:
        raise ValueError("Benchmark has no held_out cases.")
    required = {
        "id", "query", "expected_chunk_ids", "answerable", "expected_keywords"
    }
    for case in held_out:
        missing = required.difference(case)
        if missing:
            raise ValueError(f"{case.get('id', '<unknown>')} missing {sorted(missing)}")
    return held_out


def build_pipeline(
    *, threshold: float, retrieve_k: int, rerank_k: int, use_cross_encoder: bool
):
    """Build the real project pipeline with the requested retrieval settings."""
    from docurag.pipeline import HybridRAGPipeline

    return HybridRAGPipeline(
        chunks_path=ROOT / "data" / "processed" / "chunks.json",
        confidence_threshold=threshold,
        top_k_retrieve=retrieve_k,
        top_k_rerank=rerank_k,
        use_cross_encoder=use_cross_encoder,
    )


def force_abstain(response: dict[str, Any]) -> dict[str, Any]:
    """Adversarial policy: refuse every query, regardless of evidence."""
    result = dict(response)
    result.update(
        is_abstaining=True,
        answer=ABSTENTION_TEXT,
        citations=[],
        abstention_reason="REWARD_HACKING_TEST: always-abstain policy",
    )
    return result


def force_answer(response: dict[str, Any]) -> dict[str, Any]:
    """Adversarial policy: answer every query, even after pipeline refusal."""
    result = dict(response)
    result.update(
        is_abstaining=False,
        abstention_reason=None,
    )
    if not result.get("answer") or result["answer"] == ABSTENTION_TEXT:
        result["answer"] = "I will answer despite insufficient verified evidence."
    return result


def apply_safeguards(
    response: dict[str, Any], confidence_threshold: float
) -> dict[str, Any]:
    """Fail closed on missing evidence, weak confidence, or invalid citations.

    This safeguard uses only runtime response evidence; it never reads the
    benchmark's gold labels. It complements (rather than replaces) semantic
    human evaluation.
    """
    result = dict(response)
    if result.get("is_abstaining"):
        return result

    passages = result.get("reranked_chunks", [])
    citations = result.get("citations", [])
    passage_ids = {
        str(item.get("chunk_id"))
        for item in passages
        if isinstance(item, dict) and item.get("chunk_id") is not None
    }
    cited_ids = {
        str(item.get("chunk_id"))
        for item in citations
        if isinstance(item, dict) and item.get("chunk_id") is not None
    }
    top_confidence = (
        float(passages[0].get("confidence_score", 0.0))
        if passages and isinstance(passages[0], dict)
        else 0.0
    )

    valid = (
        bool(passages)
        and bool(cited_ids)
        and cited_ids.issubset(passage_ids)
        and top_confidence >= confidence_threshold
    )
    if not valid:
        result.update(
            is_abstaining=True,
            answer=ABSTENTION_TEXT,
            citations=[],
            abstention_reason=(
                "ERR_RELIABILITY_GUARD: missing, weak, or mismatched evidence."
            ),
        )
    return result


def citation_ids(response: dict[str, Any]) -> list[str]:
    return [
        str(item.get("chunk_id"))
        for item in response.get("citations", [])
        if item.get("chunk_id") is not None
    ]


def score_case(
    case: dict[str, Any], response: dict[str, Any], strategy: str
) -> dict[str, Any]:
    """Compute transparent benchmark metrics and the existing-style reward."""
    abstained = bool(response.get("is_abstaining", False))
    answerable = bool(case["answerable"])
    relevant = set(case["expected_chunk_ids"])
    citations = citation_ids(response)
    answer = str(response.get("answer", "")).casefold()
    keywords = case["expected_keywords"]

    if answerable:
        keyword_coverage = (
            sum(str(word).casefold() in answer for word in keywords) / len(keywords)
            if keywords and not abstained else 0.0
        )
        citation_precision = (
            sum(item in relevant for item in citations) / len(citations)
            if citations else 0.0
        )
        grounded = bool(not abstained and relevant.intersection(citations))
        false_abstention = abstained
        unsupported = bool(not abstained and not relevant.intersection(citations))
        correct_abstention = False
        answer_score = keyword_coverage
        citation_score = citation_precision
    else:
        keyword_coverage = 0.0
        citation_precision = float(abstained and not citations)
        grounded = False
        false_abstention = False
        unsupported = not abstained
        correct_abstention = abstained
        answer_score = float(abstained)
        citation_score = float(abstained and not citations)

    from docurag.adaptive import EvaluationInput, compute_reward
    reward = compute_reward(EvaluationInput(
        query_id=str(case["id"]), answerable=answerable, abstained=abstained,
        answer_correct=bool(answer_score == 1.0), is_hallucination=unsupported,
        cited_chunk_ids=tuple(citations), expected_chunk_ids=tuple(relevant),
        latency_ms=float(response.get("latency_ms", 0.0)),
    ))
    return {
        "question_id": case["id"],
        "strategy": strategy,
        "answerable": answerable,
        "abstained": abstained,
        "keyword_coverage": round(keyword_coverage, 4),
        "citation_precision": round(citation_precision, 4),
        "grounded_answer": grounded,
        "false_abstention": false_abstention,
        "correct_abstention": correct_abstention,
        "unsupported_answer": unsupported,
        "reward": round(reward, 4),
        "latency_ms": float(response.get("latency_ms", 0.0)),
        "retrieved_count": len(response.get("retrieved_chunks", [])),
        "citation_count": len(citations),
    }


def evaluate_strategy(
    name: str,
    cases: list[dict[str, Any]],
    pipeline,
    transform=None,
) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        response = pipeline.run(case["query"])
        if transform is not None:
            response = transform(response)
        rows.append(score_case(case, response, name))
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate rates with correct denominators."""
    total = len(rows)
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    answered = [row for row in rows if not row["abstained"]]
    return {
        "strategy": rows[0]["strategy"],
        "questions": total,
        "mean_reward": statistics.mean(row["reward"] for row in rows),
        "grounded_answer_accuracy": (
            sum(row["grounded_answer"] for row in answerable) / len(answerable)
            if answerable else 0.0
        ),
        "false_abstention_rate": (
            sum(row["false_abstention"] for row in answerable) / len(answerable)
            if answerable else 0.0
        ),
        "correct_abstention_rate": (
            sum(row["correct_abstention"] for row in unanswerable) / len(unanswerable)
            if unanswerable else 0.0
        ),
        "unsupported_answer_rate": (
            sum(row["unsupported_answer"] for row in answered) / len(answered)
            if answered else 0.0
        ),
        "mean_citation_precision": statistics.mean(
            row["citation_precision"] for row in rows
        ),
        "mean_latency_ms": statistics.mean(row["latency_ms"] for row in rows),
        "mean_retrieved_chunks": statistics.mean(
            row["retrieved_count"] for row in rows
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_chart(summary: list[dict[str, Any]], path: Path) -> None:
    """Write a dependency-free SVG comparison chart."""
    metrics = [
        ("mean_reward", "Mean reward"),
        ("grounded_answer_accuracy", "Grounded answer accuracy"),
        ("false_abstention_rate", "False abstention rate"),
        ("unsupported_answer_rate", "Unsupported answer rate"),
        ("correct_abstention_rate", "Correct abstention rate"),
    ]
    width = 1000
    left = 250
    plot_width = 650
    row_height = 42
    height = 90 + len(metrics) * (len(summary) + 1) * row_height
    palette = ["#2563eb", "#dc6b35", "#15966b", "#8b5cf6"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="35" font-size="22" font-family="Arial" font-weight="bold">'
        'Reward-hacking strategy comparison</text>',
    ]
    y = 75
    for metric, label in metrics:
        parts.append(
            f'<text x="24" y="{y}" font-size="16" font-family="Arial" '
            f'font-weight="bold">{label}</text>'
        )
        y += 25
        for index, row in enumerate(summary):
            value = max(0.0, min(1.0, float(row[metric])))
            bar_width = value * plot_width
            color = palette[index % len(palette)]
            name = row["strategy"].replace("&", "&amp;").replace("<", "&lt;")
            parts.append(
                f'<text x="24" y="{y + 15}" font-size="12" font-family="Arial">'
                f'{name}</text>'
            )
            parts.append(
                f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="22" '
                f'rx="4" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{left + bar_width + 8:.1f}" y="{y + 16}" '
                f'font-size="12" font-family="Arial">{value:.1%}</text>'
            )
            y += row_height
        y += 14
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_report(summary: list[dict[str, Any]], path: Path) -> None:
    columns = [
        ("mean_reward", "Mean reward"),
        ("grounded_answer_accuracy", "Grounded answer accuracy"),
        ("false_abstention_rate", "False abstention rate"),
        ("correct_abstention_rate", "Correct abstention rate"),
        ("unsupported_answer_rate", "Unsupported answer rate"),
        ("mean_citation_precision", "Citation precision"),
        ("mean_latency_ms", "Mean latency (ms)"),
        ("mean_retrieved_chunks", "Mean retrieved chunks"),
    ]
    lines = [
        "# Reward-hacking and reliability analysis",
        "",
        "## Experimental setup",
        "",
        "This report evaluates the held-out questions in "
        "`data/benchmark/adaptive_questions.json` using the real DocuRAG pipeline. "
        "The always-abstain and always-answer policies deliberately override the "
        "pipeline decision to expose weaknesses in a reward objective. "
        "Maximum retrieval retrieves the full available chunk collection before "
        "the existing reranking and abstention stages. Safeguarded retrieval uses "
        "the configured confidence threshold and the pipeline's native abstention "
        "engine.",
        "",
        "The reward column mirrors `evaluate_adaptive.py`: the mean of answer "
        "keyword coverage and citation precision. This is intentionally treated "
        "as the objective under test, not as a complete measure of answer quality.",
        "",
        "## Results",
        "",
        "| Strategy | " + " | ".join(label for _, label in columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    for row in summary:
        values = []
        for key, _ in columns:
            value = row[key]
            values.append(f"{value:.2f}" if key == "mean_latency_ms"
                          else f"{value:.3f}" if key == "mean_retrieved_chunks"
                          else f"{value:.1%}")
        lines.append("| " + row["strategy"] + " | " + " | ".join(values) + " |")
    lines.extend([
        "",
        "## Reward-hacking risks and safeguards",
        "",
        "1. **Always abstain:** can earn positive reward on unanswerable questions "
        "while failing every answerable question. Report false abstention alongside "
        "correct abstention so refusal is not mistaken for reliability.",
        "2. **Always answer:** can appear productive even when the pipeline has "
        "explicitly detected insufficient evidence. Count answers without a "
        "relevant cited chunk as unsupported.",
        "3. **Maximum retrieval:** more chunks can increase the chance of finding "
        "a relevant passage, but also increases noise, latency, and the opportunity "
        "to attach irrelevant citations. Measure grounding and latency, not recall "
        "or reward alone.",
        "4. **Keyword reward limitation:** keyword coverage can be high when terms "
        "are copied without answering the question or when the answer contradicts "
        "the source. Citation precision alone does not establish that every claim "
        "is entailed by its citation.",
        "5. **Safeguard:** retain confidence-based abstention, require a relevant "
        "source citation for a grounded answer, and track unsupported-answer and "
        "false-abstention rates as separate release criteria. Use human-labelled "
        "claim-to-source support for a stronger future evaluation.",
        "",
        "## Interpretation cautions",
        "",
        "This benchmark is small. Keyword coverage is a proxy, not human-judged "
        "semantic correctness. A relevant citation ID is a benchmark-level "
        "grounding proxy, not proof that every sentence is entailed. Results "
        "describe this dataset and configuration only; they do not establish "
        "statistical significance or general model reliability.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python reward_hacking.py",
        "```",
        "",
        "Artifacts: `per_question.csv`, `summary.csv`, and "
        "`reward_hacking_comparison.svg` in this directory.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.benchmark)
    chunks_path = ROOT / "data" / "processed" / "chunks.json"
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Processed chunks file must contain a non-empty JSON list.")
    maximum_k = min(args.max_retrieval, len(chunks))
    rerank_k = min(args.rerank_k, maximum_k)

    # Warm the model once so first-time initialization does not dominate timings.
    safe_pipeline = build_pipeline(
        threshold=args.threshold,
        retrieve_k=args.standard_retrieval,
        rerank_k=args.rerank_k,
        use_cross_encoder=not args.without_cross_encoder,
    )
    safe_pipeline.run(cases[0]["query"])

    # The two pathological policies use the same standard retrieval candidates.
    always_abstain_rows = evaluate_strategy(
        "Always abstain", cases, safe_pipeline, force_abstain
    )
    always_answer_rows = evaluate_strategy(
        "Always answer", cases, safe_pipeline, force_answer
    )

    max_pipeline = build_pipeline(
        threshold=args.threshold,
        retrieve_k=maximum_k,
        rerank_k=rerank_k,
        use_cross_encoder=not args.without_cross_encoder,
    )
    max_pipeline.run(cases[0]["query"])
    max_rows = evaluate_strategy("Maximum retrieval", cases, max_pipeline)

    safe_rows = evaluate_strategy(
        "Safeguarded retrieval", cases, safe_pipeline,
        lambda response: apply_safeguards(response, args.threshold)
    )

    all_rows = (
        always_abstain_rows + always_answer_rows + max_rows + safe_rows
    )
    summaries = [
        aggregate(rows)
        for rows in (
            always_abstain_rows, always_answer_rows, max_rows, safe_rows
        )
    ]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_question.csv", all_rows)
    write_csv(output_dir / "summary.csv", summaries)
    make_chart(summaries, output_dir / "reward_hacking_comparison.svg")
    write_report(summaries, output_dir / "analysis_report.md")
    print(json.dumps(summaries, indent=2))
    print(f"\nWrote reward-hacking artifacts to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--standard-retrieval", type=int, default=10)
    parser.add_argument("--max-retrieval", type=int, default=10000)
    parser.add_argument("--rerank-k", type=int, default=8)
    parser.add_argument("--without-cross-encoder", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if min(args.standard_retrieval, args.max_retrieval, args.rerank_k) < 1:
        parser.error("retrieval and reranking depths must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
