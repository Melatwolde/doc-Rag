# Adaptive retrieval experiment

## Design

- Held-out questions per seed: 8; UCB training questions: 8.
- Random seeds: 17, 42, 2025.
- Baseline: fixed retrieval depth of 5; adaptive policy: UCB1 over depths 1–5.
- Reranker: hybrid-confidence ordering; rerank depth: 3.
- Reward = 0.5 × answer accuracy + 0.5 × citation accuracy, on a 0–1 scale.
- Answer accuracy is expected-keyword coverage for answerable questions and correct abstention for unanswerable questions.
- Citation accuracy is citation precision for answerable questions; an unanswerable question scores 1 only when the system abstains without citing.
- The UCB policy is trained on the training split. Held-out evaluation is prequential: each action is chosen before its answer is scored, then that score is fed back before the next held-out action.
- Latency measures a warmed pipeline call (model initialization excluded); P95 uses nearest-rank over held-out responses.
- Means and sample standard deviations are across seeds. Seed-specific question order and UCB tie-breaking are randomized; model inference itself is deterministic.

## Results

| Metric | Fixed top-5 (mean ± SD) | Adaptive UCB1 (mean ± SD) |
|---|---:|---:|
| Average reward | 0.729 ± 0.000 | 0.806 ± 0.022 |
| Answer accuracy | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Citation accuracy | 0.458 ± 0.000 | 0.611 ± 0.043 |
| Mean response time (s) | 0.0137 ± 0.0006 | 0.0140 ± 0.0010 |
| P95 latency (s) | 0.0165 ± 0.0013 | 0.0172 ± 0.0021 |

## Interpretation and limitations

On this benchmark, adaptive UCB1 achieved higher mean reward by 0.076.
This is a small, documentation-derived benchmark, not a significance test or proof of general superiority. Keyword coverage is a proxy for human-judged answer correctness, and citation precision does not measure citation recall. In the prequential simulation, held-out labels serve as immediate oracle feedback after each question; a deployed system would need a real feedback signal. Results are therefore specific to this benchmark, question order, reward definition, and configuration.

Detailed per-question and per-seed results are in `per_question.csv` and `results_per_seed.csv`; aggregate means and sample standard deviations are in `results_summary.csv`. Error bars in the SVG charts show sample standard deviation across seeds.
