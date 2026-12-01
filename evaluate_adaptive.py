"""Compare fixed top-5 retrieval with a UCB1 adaptive retrieval policy."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import statistics
import sys
import time
import tempfile
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BENCHMARK_PATH = ROOT_DIR / "data" / "benchmark" / "adaptive_questions_v2.json"
OUTPUT_DIR = ROOT_DIR / "data" / "evaluation" / "adaptive"
DEFAULT_SEEDS = (17, 42, 2025)
RETRIEVAL_ARMS = (3, 5, 8)


class FixedKPolicy:
    """Baseline policy that always retrieves exactly five chunks."""

    def select_k(self) -> int:
        return 5


class UCB1Policy:
    """Compatibility adapter over the authoritative adaptive controller.

    The evaluator deliberately contains no UCB implementation: selections,
    validation, and updates all delegate to ``AdaptiveController``.
    """

    def __init__(
        self,
        arms: tuple[int, ...] = RETRIEVAL_ARMS,
        *,
        seed: int,
        exploration: float = math.sqrt(2.0),
    ) -> None:
        from docurag.adaptive import AdaptiveController
        if not arms or len(set(arms)) != len(arms) or any(arm < 1 for arm in arms):
            raise ValueError("arms must be unique positive retrieval depths")
        self.arms = tuple(arms)
        self._temporary_state = tempfile.TemporaryDirectory()
        self.controller = AdaptiveController(
            actions=self.arms, seed=seed, exploration_weight=exploration,
            state_path=Path(self._temporary_state.name) / "bandit.json", auto_save=False,
        )

    @property
    def counts(self) -> dict[int, int]:
        return {arm: self.controller.bandit.get_count(arm) for arm in self.arms}

    @property
    def reward_sums(self) -> dict[int, float]:
        return {arm: self.controller.bandit.get_cumulative_reward(arm) for arm in self.arms}

    def select_k(self) -> int:
        return self.controller.select_action()

    def update(self, arm: int, reward: float) -> None:
        self.controller.record_feedback(arm, reward)


def score_response(case: dict[str, Any], response: dict[str, Any]) -> dict[str, float]:
    """Score an outcome with the production reward engine."""
    from docurag.adaptive import EvaluationInput, compute_reward

    abstaining = bool(response["is_abstaining"])
    relevant_ids = set(case.get("expected_chunk_ids", case.get("relevant_chunk_ids", [])))
    citations = [
        str(item.get("chunk_id")) if isinstance(item, dict) else str(item)
        for item in response.get("citations", [])
    ]

    if case["is_answerable"]:
        expected_keywords = case["expected_keywords"]
        answer = response.get("answer", "").casefold()
        if not expected_keywords:
            answer_accuracy = float(not abstaining)
        elif abstaining:
            answer_accuracy = 0.0
        else:
            answer_accuracy = sum(
                keyword.casefold() in answer for keyword in expected_keywords
            ) / len(expected_keywords)
        citation_accuracy = (
            sum(citation in relevant_ids for citation in citations) / len(citations)
            if citations
            else 0.0
        )
    else:
        answer_accuracy = float(abstaining)
        citation_accuracy = float(abstaining and not citations)

    answer_correct = bool(answer_accuracy == 1.0)
    reward = compute_reward(EvaluationInput(
        query_id=str(case.get("id", "evaluation-case")), answerable=bool(case["is_answerable"]),
        abstained=abstaining, answer_correct=answer_correct,
        is_hallucination=not bool(response.get("nli_passed", True)),
        cited_chunk_ids=tuple(citations), expected_chunk_ids=tuple(relevant_ids),
        latency_ms=float(response.get("latency_ms", 0.0)),
    ))
    return {
        "reward": reward,
        "answer_accuracy": answer_accuracy,
        "citation_accuracy": citation_accuracy,
    }


def percentile_95(values: list[float]) -> float:
    """Return the nearest-rank 95th percentile."""
    if not values:
        raise ValueError("at least one latency value is required")
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def _validate_benchmark(cases: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(cases, list):
        raise ValueError("benchmark must be a JSON list")
    if any(not isinstance(case, dict) for case in cases):
        raise ValueError("every benchmark case must be a JSON object")
    train = [case for case in cases if case.get("split") == "train"]
    held_out = [case for case in cases if case.get("split") in {"held_out", "test"}]
    if not train or not held_out:
        raise ValueError("benchmark requires non-empty train and held_out splits")
    required = {"id", "query", "expected_keywords"}
    for case in cases:
        if "is_answerable" not in case and "answerable" in case:
            case["is_answerable"] = case["answerable"]
        if "relevant_chunk_ids" not in case and "expected_chunk_ids" in case:
            case["relevant_chunk_ids"] = case["expected_chunk_ids"]
        required_with_answerability = required | {"is_answerable"}
        missing = required_with_answerability.difference(case)
        if missing:
            raise ValueError(f"benchmark case is missing fields: {sorted(missing)}")
        if not case["query"].strip():
            raise ValueError(f"benchmark case {case['id']} has an empty query")
        if case.get("split") not in {"train", "validation", "held_out", "test"}:
            raise ValueError(f"benchmark case {case['id']} has an unsupported split")
        expected_ids = case.get("expected_chunk_ids", case.get("relevant_chunk_ids"))
        if not isinstance(expected_ids, list):
            raise ValueError(f"expected_chunk_ids must be a list for case {case['id']}")
        if not isinstance(case["expected_keywords"], list):
            raise ValueError(f"expected_keywords must be a list for case {case['id']}")
        if not isinstance(case["is_answerable"], bool):
            raise ValueError(f"is_answerable must be a boolean for case {case['id']}")
        if bool(case["is_answerable"]) != bool(expected_ids):
            raise ValueError(
                f"answerability and relevant_chunk_ids disagree for case {case['id']}"
            )
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("benchmark case IDs must be unique")
    return train, held_out


def _build_pipelines(use_cross_encoder: bool) -> dict[int, Any]:
    from docurag.pipeline import HybridRAGPipeline
    from docurag.retrieval.hybrid_search import HybridRetriever

    chunks_path = ROOT_DIR / "data" / "processed" / "chunks.json"
    retriever = HybridRetriever.from_json(chunks_path)
    reranker = None
    if use_cross_encoder:
        from docurag.reranking.cross_encoder import CrossEncoderReranker

        reranker = CrossEncoderReranker()

    return {
        k: HybridRAGPipeline(
            chunks_path=chunks_path,
            top_k_retrieve=k,
            # Context depth is the selected action, never a fixed value.
            top_k_rerank=k,
            hybrid_retriever=retriever,
            cross_encoder_reranker=reranker,
            use_cross_encoder=use_cross_encoder,
        )
        for k in RETRIEVAL_ARMS
    }


def _evaluate_response(
    pipeline: Any,
    case: dict[str, Any],
    *,
    seed: int,
    system: str,
    selected_k: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    response = pipeline.run(case["query"])
    latency = time.perf_counter() - start
    metrics = score_response(case, response)
    return {
        "seed": seed,
        "question_id": case["id"],
        "system": system,
        "selected_k": selected_k,
        **metrics,
        "latency_sec": latency,
    }


def run_experiment(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    use_cross_encoder: bool = True,
    benchmark_path: Path = BENCHMARK_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least three unique random seeds")

    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    train_cases, held_out_cases = _validate_benchmark(cases)
    pipelines = _build_pipelines(use_cross_encoder)

    # Exclude first-use model initialization from measured response latency.
    pipelines[5].run(train_cases[0]["query"])

    per_question: list[dict[str, Any]] = []
    fixed_k = FixedKPolicy().select_k()
    for seed in seeds:
        rng = random.Random(seed)
        shuffled_train = list(train_cases)
        shuffled_held_out = list(held_out_cases)
        rng.shuffle(shuffled_train)
        rng.shuffle(shuffled_held_out)

        policy = UCB1Policy(seed=seed)
        for case in shuffled_train:
            selected_k = policy.select_k()
            response = pipelines[selected_k].run(case["query"])
            policy.update(selected_k, score_response(case, response)["reward"])

        for case in shuffled_held_out:
            selected_k = policy.select_k()
            adaptive_first = bool(rng.getrandbits(1))
            ordered_systems = (
                [("ucb1", selected_k), ("fixed_k5", fixed_k)]
                if adaptive_first
                else [("fixed_k5", fixed_k), ("ucb1", selected_k)]
            )
            case_results: dict[str, dict[str, Any]] = {}
            for system, k in ordered_systems:
                row = _evaluate_response(
                    pipelines[k],
                    case,
                    seed=seed,
                    system=system,
                    selected_k=k,
                )
                case_results[system] = row
            # Final-test policy is frozen: held-out labels are metrics only,
            # never feedback for the learner.
            adaptive_result = case_results["ucb1"]
            per_question.extend(case_results.values())

    per_seed = _aggregate_per_seed(per_question)
    summary = _aggregate_summary(per_seed)
    return per_question, per_seed, summary


def _aggregate_per_seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ("reward", "answer_accuracy", "citation_accuracy", "latency_sec")
    results = []
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["seed"], row["system"]), []).append(row)

    for (seed, system), group in sorted(grouped.items()):
        record: dict[str, Any] = {
            "seed": seed,
            "system": system,
            "n_questions": len(group),
        }
        for metric in metrics[:3]:
            record[f"mean_{metric}"] = statistics.mean(row[metric] for row in group)
        latencies = [row["latency_sec"] for row in group]
        record["mean_response_time_sec"] = statistics.mean(latencies)
        record["p95_latency_sec"] = percentile_95(latencies)
        record["mean_selected_k"] = statistics.mean(row["selected_k"] for row in group)
        results.append(record)
    return results


SUMMARY_METRICS = {
    "mean_reward": "mean_reward",
    "mean_answer_accuracy": "mean_answer_accuracy",
    "mean_citation_accuracy": "mean_citation_accuracy",
    "mean_response_time_sec": "mean_response_time_sec",
    "p95_latency_sec": "p95_latency_sec",
    "mean_selected_k": "mean_selected_k",
}


def _aggregate_summary(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for system in ("fixed_k5", "ucb1"):
        system_rows = [row for row in per_seed if row["system"] == system]
        for output_metric, seed_metric in SUMMARY_METRICS.items():
            values = [row[seed_metric] for row in system_rows]
            summary.append({
                "system": system,
                "metric": output_metric,
                "mean": statistics.mean(values),
                "std": statistics.stdev(values),
                "unit": "seconds" if output_metric.endswith("_sec") else (
                    "chunks" if output_metric == "mean_selected_k" else "0-1"
                ),
            })
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summary_lookup(summary: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["system"], row["metric"]): row for row in summary}


def _svg_grouped_bars(
    path: Path,
    *,
    title: str,
    metrics: list[tuple[str, str]],
    summary: list[dict[str, Any]],
    maximum: float,
    value_format: str,
) -> None:
    width, height = 780, 360
    left, top, plot_width, plot_height = 78, 55, 650, 235
    lookup = _summary_lookup(summary)
    colors = {"fixed_k5": "#5B7FA3", "ucb1": "#E58B3A"}
    names = {"fixed_k5": "Fixed top-5", "ucb1": "Adaptive UCB1"}
    group_width = plot_width / len(metrics)
    bar_width = 48
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" '
        f'font-family="Arial" font-size="18" font-weight="bold">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        fraction = tick / 4
        y = top + plot_height * (1 - fraction)
        value = maximum * fraction
        svg.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" '
            'stroke="#dddddd"/>'
        )
        svg.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="Arial" font-size="11">{value:{value_format}}</text>'
        )
    for index, (label, metric) in enumerate(metrics):
        center = left + group_width * (index + 0.5)
        for bar_index, system in enumerate(("fixed_k5", "ucb1")):
            record = lookup[(system, metric)]
            mean = record["mean"]
            deviation = record["std"]
            x = center + (bar_index - 0.5) * (bar_width + 10) - bar_width / 2
            bar_height = mean / maximum * plot_height
            y = top + plot_height - bar_height
            svg.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" '
                f'height="{bar_height:.1f}" fill="{colors[system]}"/>'
            )
            error = deviation / maximum * plot_height
            error_x = x + bar_width / 2
            error_top = max(top, y - error)
            error_bottom = min(top + plot_height, y + error)
            svg.extend([
                f'<line x1="{error_x:.1f}" y1="{error_top:.1f}" '
                f'x2="{error_x:.1f}" y2="{error_bottom:.1f}" stroke="#222" stroke-width="1.5"/>',
                f'<line x1="{error_x - 6:.1f}" y1="{error_top:.1f}" '
                f'x2="{error_x + 6:.1f}" y2="{error_top:.1f}" stroke="#222"/>',
                f'<line x1="{error_x - 6:.1f}" y1="{error_bottom:.1f}" '
                f'x2="{error_x + 6:.1f}" y2="{error_bottom:.1f}" stroke="#222"/>',
                f'<text x="{error_x:.1f}" y="{max(top + 10, y - error - 5):.1f}" '
                f'text-anchor="middle" font-family="Arial" font-size="10">'
                f'{mean:{value_format}}</text>',
            ])
        svg.append(
            f'<text x="{center:.1f}" y="{top + plot_height + 22}" text-anchor="middle" '
            f'font-family="Arial" font-size="12">{html.escape(label)}</text>'
        )
    legend_y = height - 20
    for index, system in enumerate(("fixed_k5", "ucb1")):
        x = width / 2 - 100 + index * 130
        svg.append(f'<rect x="{x:.1f}" y="{legend_y - 11}" width="14" height="14" fill="{colors[system]}"/>')
        svg.append(
            f'<text x="{x + 20:.1f}" y="{legend_y}" font-family="Arial" font-size="12">'
            f'{names[system]}</text>'
        )
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def _write_report(
    path: Path,
    *,
    seeds: tuple[int, ...],
    train_count: int,
    held_out_count: int,
    use_cross_encoder: bool,
    summary: list[dict[str, Any]],
) -> None:
    lookup = _summary_lookup(summary)
    metric_labels = (
        ("mean_reward", "Average reward"),
        ("mean_answer_accuracy", "Answer accuracy"),
        ("mean_citation_accuracy", "Citation accuracy"),
        ("mean_response_time_sec", "Mean response time (s)"),
        ("p95_latency_sec", "P95 latency (s)"),
    )
    lines = [
        "# Adaptive retrieval experiment",
        "",
        "## Design",
        "",
        f"- Held-out questions per seed: {held_out_count}; UCB training questions: {train_count}.",
        f"- Random seeds: {', '.join(map(str, seeds))}.",
        "- Baseline: fixed retrieval depth of 5; adaptive policy: UCB1 over depths 1–5.",
        f"- Reranker: {'cross-encoder' if use_cross_encoder else 'hybrid-confidence ordering'}; final context depth equals selected k (3, 5, or 8).",
        "- Reward = 0.5 × answer accuracy + 0.5 × citation accuracy, on a 0–1 scale.",
        "- Answer accuracy is expected-keyword coverage for answerable questions and correct abstention for unanswerable questions.",
        "- Citation accuracy is citation precision for answerable questions; an unanswerable question scores 1 only when the system abstains without citing.",
        "- The UCB policy is trained on the training split. Held-out evaluation is prequential: each action is chosen before its answer is scored, then that score is fed back before the next held-out action.",
        "- Latency measures a warmed pipeline call (model initialization excluded); P95 uses nearest-rank over held-out responses.",
        "- Means and sample standard deviations are across seeds. Seed-specific question order and UCB tie-breaking are randomized; model inference itself is deterministic.",
        "",
        "## Results",
        "",
        "| Metric | Fixed top-5 (mean ± SD) | Adaptive UCB1 (mean ± SD) |",
        "|---|---:|---:|",
    ]
    for metric, label in metric_labels:
        fixed = lookup[("fixed_k5", metric)]
        adaptive = lookup[("ucb1", metric)]
        if metric.endswith("_sec"):
            fixed_value = f"{fixed['mean']:.4f} ± {fixed['std']:.4f}"
            adaptive_value = f"{adaptive['mean']:.4f} ± {adaptive['std']:.4f}"
        else:
            fixed_value = f"{fixed['mean']:.3f} ± {fixed['std']:.3f}"
            adaptive_value = f"{adaptive['mean']:.3f} ± {adaptive['std']:.3f}"
        lines.append(f"| {label} | {fixed_value} | {adaptive_value} |")

    reward_delta = (
        lookup[("ucb1", "mean_reward")]["mean"]
        - lookup[("fixed_k5", "mean_reward")]["mean"]
    )
    if reward_delta > 0:
        conclusion = (
            f"On this benchmark, adaptive UCB1 achieved higher mean reward by "
            f"{reward_delta:.3f}."
        )
    elif reward_delta < 0:
        conclusion = (
            f"On this benchmark, adaptive UCB1 did not outperform the fixed baseline "
            f"in mean reward (difference {reward_delta:.3f})."
        )
    else:
        conclusion = "On this benchmark, the systems had the same mean reward."
    lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        conclusion,
        "This is a small, documentation-derived benchmark, not a significance test or proof of general superiority. Keyword coverage is a proxy for human-judged answer correctness, and citation precision does not measure citation recall. In the prequential simulation, held-out labels serve as immediate oracle feedback after each question; a deployed system would need a real feedback signal. Results are therefore specific to this benchmark, question order, reward definition, and configuration.",
        "",
        "Detailed per-question and per-seed results are in `per_question.csv` and `results_per_seed.csv`; aggregate means and sample standard deviations are in `results_summary.csv`. Error bars in the SVG charts show sample standard deviation across seeds.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def save_results(
    per_question: list[dict[str, Any]],
    per_seed: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...],
    train_count: int,
    held_out_count: int,
    use_cross_encoder: bool,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "per_question.csv",
        per_question,
        ["seed", "question_id", "system", "selected_k", "reward",
         "answer_accuracy", "citation_accuracy", "latency_sec"],
    )
    _write_csv(
        output_dir / "results_per_seed.csv",
        per_seed,
        ["seed", "system", "n_questions", "mean_reward", "mean_answer_accuracy",
         "mean_citation_accuracy", "mean_response_time_sec", "p95_latency_sec",
         "mean_selected_k"],
    )
    _write_csv(
        output_dir / "results_summary.csv",
        summary,
        ["system", "metric", "mean", "std", "unit"],
    )

    _svg_grouped_bars(
        output_dir / "quality_comparison.svg",
        title="Quality metrics by retrieval policy (mean ± sample SD)",
        metrics=[
            ("Average reward", "mean_reward"),
            ("Answer accuracy", "mean_answer_accuracy"),
            ("Citation accuracy", "mean_citation_accuracy"),
        ],
        summary=summary,
        maximum=1.0,
        value_format=".2f",
    )
    latency_max = max(
        row["mean"] + row["std"]
        for row in summary
        if row["metric"] in {"mean_response_time_sec", "p95_latency_sec"}
    )
    _svg_grouped_bars(
        output_dir / "latency_comparison.svg",
        title="Latency by retrieval policy (mean ± sample SD)",
        metrics=[
            ("Mean response", "mean_response_time_sec"),
            ("P95 latency", "p95_latency_sec"),
        ],
        summary=summary,
        maximum=max(latency_max * 1.1, 0.001),
        value_format=".3f",
    )
    _write_report(
        output_dir / "analysis_report.md",
        seeds=seeds,
        train_count=train_count,
        held_out_count=held_out_count,
        use_cross_encoder=use_cross_encoder,
        summary=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="At least three unique random seeds (default: 17 42 2025).",
    )
    parser.add_argument(
        "--without-cross-encoder",
        action="store_true",
        help="Use hybrid-confidence ordering instead of cross-encoder reranking.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARK_PATH,
        help="Path to the benchmark JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for CSVs, charts, and the analysis report.",
    )
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    with args.benchmark.open("r", encoding="utf-8") as input_file:
        train_cases, held_out_cases = _validate_benchmark(json.load(input_file))
    per_question, per_seed, summary = run_experiment(
        seeds=seeds,
        use_cross_encoder=not args.without_cross_encoder,
        benchmark_path=args.benchmark,
    )
    save_results(
        per_question,
        per_seed,
        summary,
        seeds=seeds,
        train_count=len(train_cases),
        held_out_count=len(held_out_cases),
        use_cross_encoder=not args.without_cross_encoder,
        output_dir=args.output_dir,
    )
    print(f"Experiment results written to {args.output_dir}")
    print(f"Per-seed records: {len(per_seed)}; held-out question runs: {len(per_question)}")
    print(f"Analysis report: {args.output_dir / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
