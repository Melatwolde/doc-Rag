# Adaptive retrieval evaluation

Run the fixed-top-5 versus UCB1 experiment from the repository root:

```powershell
python evaluate_adaptive.py
```

By default, the script runs seeds `17`, `42`, and `2025`, using the cross-encoder reranker. Use `--seeds 1 2 3` to specify another set of at least three unique seeds, `--without-cross-encoder` to use hybrid-confidence ranking, or `--output-dir PATH` to change the artifact directory.

The benchmark at `data/benchmark/adaptive_questions.json` has separate training and held-out question splits. UCB1 is trained on the training questions. For each held-out question, it selects a retrieval depth before seeing the response, receives the reference-scored reward after that response, and updates before the next question. The fixed baseline always retrieves five chunks. The reward is the mean of answer accuracy and citation accuracy. Answer accuracy is keyword coverage for answerable questions and correct abstention for unanswerable questions; citation accuracy is citation precision, with correct no-citation abstention on unanswerable questions.

Results include per-question and per-seed CSVs, a mean/sample-standard-deviation summary CSV, quality and latency SVG charts, and an analysis report under `data/evaluation/adaptive/`. Latency is measured on warmed pipeline calls, with initial model loading excluded; P95 uses the nearest-rank definition. The analysis report states the result observed on this small benchmark and its limitations; it does not claim statistical significance or general superiority.