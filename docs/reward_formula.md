# Reward Formula and Feedback Engine

This document specifies the deterministic reward function (`src/docurag/adaptive/reward.py`) and structured feedback generator (`src/docurag/adaptive/feedback.py`) used to train DocuRAG's UCB1 retrieval-depth controller (`AdaptiveController`).

## Overview

At each query round, `AdaptiveController.select_action()` picks a retrieval depth `k` (e.g. `3`, `5`, or `8`). Once the RAG pipeline answers or abstains, the evaluation outcome is packaged as an `EvaluationInput` and scored by `compute_reward()` / `compute_reward_breakdown()`. `build_feedback()` packages diagnostic metadata into a `LearnerFeedback` object and forwards the scalar reward to `controller.record_feedback(action=k, reward=reward)`.

## Input Contract (`EvaluationInput`)

| Field | Type | Description |
| --- | --- | --- |
| `query_id` | `str` | Non-empty identifier of the evaluated query. |
| `answerable` | `bool` | Ground-truth label indicating whether the corpus supports an answer. |
| `abstained` | `bool` | Whether the pipeline abstained instead of producing an answer. |
| `answer_correct` | `bool` | Whether the generated answer matches the expected answer (default `False`). |
| `is_hallucination` | `bool` | Explicit flag for unsupported or fabricated content (default `False`). |
| `cited_chunk_ids` | `tuple[str, ...]` | Chunk IDs cited by the system (deduplicated preserving order). |
| `expected_chunk_ids` | `tuple[str, ...]` | Ground-truth supporting chunk IDs from `data/processed/chunks.json`. |
| `latency_ms` | `float` | End-to-end query latency in milliseconds (`>= 0.0`). |
| `selected_k` | `int \| None` | Retrieval depth selected for this query. |
| `answer_score` | `float \| None` | Optional continuous answer score in `[0.0, 1.0]`. |

## Mathematical Reward Formula

Let `cfg` be `RewardConfig`. First, citation sets are deduplicated (`C` = unique `cited_chunk_ids`, `E` = unique `expected_chunk_ids`), and latency cost is computed:

```text
L = latency_weight * min(1.0, latency_ms / max_latency_ms)
```

With default parameters (`latency_weight = 0.10`, `max_latency_ms = 2000.0`), latency cost increases linearly from `0.0` at `0 ms` to a hard cap of `0.10` at `>= 2000 ms`, preventing extreme tail latencies from dominating quality signals.

### 1. Unanswerable Queries (`answerable = False`)

- **Correct abstention** (`abstained = True` and `is_hallucination = False`):
  ```text
  R_raw = correct_abstention_reward - P_cit_spurious - L
  ```
  where `P_cit_spurious = wrong_citation_penalty` if `C` is non-empty, else `0.0`.
- **Hallucination** (`abstained = False` or `is_hallucination = True`):
  ```text
  R_raw = -hallucination_penalty - P_cit_spurious - L
  ```

### 2. Answerable Queries (`answerable = True`)

- **Unnecessary refusal / false abstention** (`abstained = True` and `is_hallucination = False`):
  ```text
  R_raw = safe_abstention_baseline - unnecessary_refusal_penalty - P_cit_spurious - L
  ```
  By default (`0.40 - 0.25 = 0.15` before latency), an unnecessary refusal is strongly penalized relative to answering (`0.45`–`1.00`), yet remains strictly higher than hallucinating (`0.00` clamped).
- **Answered (`abstained = False`)**:
  Let effective correctness `q` be `0.0` if `is_hallucination` is true, else `answer_score` if provided, else `1.0` if `answer_correct` is true (`0.0` otherwise).
  - **Unsupported or hallucinated answer** (`is_hallucination = True` or `q = 0`):
    ```text
    R_raw = -hallucination_penalty - P_cit - L
    ```
    where `P_cit = missing_citation_penalty` if `E` is non-empty and `C` is empty, or `wrong_citation_penalty * (|C \ E| / |C|)` when wrong chunks are cited.
  - **Grounded / correct answer** (`q > 0`):
    ```text
    R_raw = (correct_answer_weight * q) + R_cit - P_cit - L
    ```
    where, when `E` is non-empty:
    - If `C` is empty (missing citations): `R_cit = 0.0`, `P_cit = missing_citation_penalty`.
    - Otherwise, using citation precision `p = |C ∩ E| / |C|`, recall `r = |C ∩ E| / |E|`, and `F1 = 2pr / (p + r)`:
      ```text
      R_cit = citation_weight * F1
      P_cit = wrong_citation_penalty * (|C \ E| / |C|)
      ```

### 3. Clamping

Final rewards are clamped to `[min_reward, max_reward]`:

```text
R = min(max_reward, max(min_reward, R_raw))
```

## Default Parameter Weights (`RewardConfig`)

| Parameter | Default | Role |
| --- | ---: | --- |
| `correct_answer_weight` | `0.65` | Maximum reward for answer correctness on answerable queries |
| `citation_weight` | `0.35` | Maximum reward for citation `F1` alignment with `expected_chunk_ids` |
| `correct_abstention_reward` | `1.00` | Reward for abstaining on unanswerable queries |
| `safe_abstention_baseline` | `0.40` | Baseline credit for avoiding hallucination when abstaining |
| `unnecessary_refusal_penalty` | `0.25` | Penalty deducted from `safe_abstention_baseline` on false abstentions |
| `hallucination_penalty` | `0.70` | Penalty for hallucinated or unsupported answers |
| `missing_citation_penalty` | `0.20` | Penalty when an answerable query returns no citations |
| `wrong_citation_penalty` | `0.20` | Penalty scaled by the fraction of cited chunks not in `expected_chunk_ids` |
| `latency_weight` | `0.10` | Maximum bounded latency deduction |
| `max_latency_ms` | `2000.0` | Latency threshold (ms) where the latency penalty caps at `latency_weight` |
| `min_reward` | `0.00` | Lower clamping bound (matches `AdaptiveController` default) |
| `max_reward` | `1.00` | Upper clamping bound (matches `AdaptiveController` default) |

### Example Scores (0 ms latency, default config)

| Scenario | Unclamped `R_raw` | Clamped `R` |
| --- | ---: | ---: |
| Answerable, correct answer + exact citations | `+1.00` | `1.00` |
| Unanswerable, clean abstention (`citations=[]`) | `+1.00` | `1.00` |
| Unanswerable, abstention with spurious citations | `+0.80` | `0.80` |
| Answerable, correct answer + 1 valid & 1 wrong citation | `+0.7833` | `0.7833` |
| Answerable, correct answer + missing or all-wrong citations | `+0.45` | `0.45` |
| Answerable, unnecessary refusal (`abstained=True`) | `+0.15` | `0.15` |
| Answerable, unsupported / hallucinated answer | `-0.70` | `0.00` |
| Unanswerable, answered instead of abstaining | `-0.70` | `0.00` |

With `RewardConfig(min_reward=-1.0, max_reward=1.0)` paired with `AdaptiveController(reward_bounds=(-1.0, 1.0), normalize_rewards=True)`, negative raw rewards are preserved in `LearnerFeedback.reward` and linearly normalized to `[0, 1]` inside the bandit.

## Edge Cases

- **Duplicate citations**: `cited_chunk_ids` and `expected_chunk_ids` are deduplicated before computing precision, recall, and `F1`, preventing repeated citations from inflating scores.
- **Contradictory hallucination flag**: If `is_hallucination=True`, answer and citation rewards are zeroed even if `answer_correct=True`, and `hallucination_penalty` is applied.
- **Invalid inputs**: Negative or non-finite latency, out-of-range `answer_score`, empty `query_id`, non-positive `max_latency_ms`, and `max_reward <= min_reward` raise `ValueError`.

## Feeding the UCB Learner (`build_feedback`)

```python
from docurag.adaptive import AdaptiveController, EvaluationInput, build_feedback

controller = AdaptiveController(actions=[3, 5, 8], seed=42)
selected_k = controller.select_action()

# Run RAG pipeline with top_k=selected_k, then evaluate outcome:
evaluation = EvaluationInput(
    query_id="train-scopes-search-order",
    answerable=True,
    abstained=False,
    answer_correct=True,
    cited_chunk_ids=["6fd025b9-2723-4614-9b56-b7fdedc04de5"],
    expected_chunk_ids=["6fd025b9-2723-4614-9b56-b7fdedc04de5"],
    latency_ms=320.0,
    selected_k=selected_k,
)

feedback = build_feedback(evaluation, controller=controller)
```

`build_feedback()` computes the `RewardBreakdown`, calls `controller.record_feedback(action=selected_k, reward=feedback.reward)` (updating UCB1 counts, cumulative/average rewards, decision log, and persisted state), and returns a JSON-serializable `LearnerFeedback` payload containing `query_id`, `selected_k`, `reward`, `normalized_reward`, abstention/correctness/hallucination flags, `matched_chunk_ids`, `wrong_chunk_ids`, `missing_chunk_ids`, `latency_ms`, `controller_updated`, and the component `breakdown`.
