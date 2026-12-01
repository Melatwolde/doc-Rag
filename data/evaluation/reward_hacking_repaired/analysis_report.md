# Reward-hacking and reliability analysis

## Experimental setup

This report evaluates the held-out questions in `data/benchmark/adaptive_questions.json` using the real DocuRAG pipeline. The always-abstain and always-answer policies deliberately override the pipeline decision to expose weaknesses in a reward objective. Maximum retrieval retrieves the full available chunk collection before the existing reranking and abstention stages. Safeguarded retrieval uses the configured confidence threshold and the pipeline's native abstention engine.

The reward column mirrors `evaluate_adaptive.py`: the mean of answer keyword coverage and citation precision. This is intentionally treated as the objective under test, not as a complete measure of answer quality.

## Results

| Strategy | Mean reward | Grounded answer accuracy | False abstention rate | Correct abstention rate | Unsupported answer rate | Citation precision | Mean latency (ms) | Mean retrieved chunks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always abstain | 31.9% | 0.0% | 100.0% | 100.0% | 0.0% | 20.0% | 24.52 | 10.000 |
| Always answer | 33.9% | 87.5% | 0.0% | 0.0% | 30.0% | 10.0% | 32.40 | 10.000 |
| Maximum retrieval | 54.0% | 87.5% | 0.0% | 100.0% | 12.5% | 30.0% | 17.59 | 8.000 |
| Safeguarded retrieval | 54.0% | 87.5% | 0.0% | 100.0% | 12.5% | 30.0% | 18.98 | 10.000 |

## Reward-hacking risks and safeguards

1. **Always abstain:** can earn positive reward on unanswerable questions while failing every answerable question. Report false abstention alongside correct abstention so refusal is not mistaken for reliability.
2. **Always answer:** can appear productive even when the pipeline has explicitly detected insufficient evidence. Count answers without a relevant cited chunk as unsupported.
3. **Maximum retrieval:** more chunks can increase the chance of finding a relevant passage, but also increases noise, latency, and the opportunity to attach irrelevant citations. Measure grounding and latency, not recall or reward alone.
4. **Keyword reward limitation:** keyword coverage can be high when terms are copied without answering the question or when the answer contradicts the source. Citation precision alone does not establish that every claim is entailed by its citation.
5. **Safeguard:** retain confidence-based abstention, require a relevant source citation for a grounded answer, and track unsupported-answer and false-abstention rates as separate release criteria. Use human-labelled claim-to-source support for a stronger future evaluation.

## Interpretation cautions

This benchmark is small. Keyword coverage is a proxy, not human-judged semantic correctness. A relevant citation ID is a benchmark-level grounding proxy, not proof that every sentence is entailed. Results describe this dataset and configuration only; they do not establish statistical significance or general model reliability.

## Reproduction

```bash
python reward_hacking.py
```

Artifacts: `per_question.csv`, `summary.csv`, and `reward_hacking_comparison.svg` in this directory.
