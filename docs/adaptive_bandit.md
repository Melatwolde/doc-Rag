# Adaptive retrieval depth with UCB1

## What is a multi-armed bandit?

A multi-armed bandit is an online decision-making algorithm. At each round it
chooses one of several actions (the "arms") and receives a numerical reward. The
goal is to maximize cumulative reward even though the learner does not initially
know which action is best. It must balance **exploration** (trying uncertain
actions) with **exploitation** (using the action that has worked well so far).

## Why UCB1 for DocuRAG?

UCB1 is a deterministic, sample-efficient exploration strategy that does not
need an external reinforcement-learning library. It is a good fit because:

- DocuRAG has only three retrieval configurations, so statistics are cheap.
- Feedback arrives after every evaluated question, matching the bandit loop.
- UCB1 explores each action enough to avoid ignoring a good configuration while
  progressively favouring configurations with higher observed reward.
- The algorithm is transparent, easy to test, and reproducible with a seed.

## The three retrieval actions

Each action is the number of final reranked document chunks passed to answer
generation:

| Action | Retrieval configuration |
| ------ | ----------------------- |
| `3`    | Pass the top 3 chunks  |
| `5`    | Pass the top 5 chunks  |
| `8`    | Pass the top 8 chunks  |

The learner only chooses this final context size. Candidate retrieval, reranking,
generation, verification, and reward calculation remain in their existing
modules.

## UCB1 formula

For each action `a`:

```text
UCB(a) = Q(a) + c * sqrt(ln(t) / N(a))
```

- `Q(a)` is the average normalized reward observed for action `a`.
- `N(a)` is the number of times action `a` has been selected.
- `t` is the total number of decisions, `sum(N(a))`.
- `c` is the configurable exploration weight (`exploration_weight`).

The selected action is the one with the largest `UCB(a)`. Ties are resolved by a
seeded exploration order so identical seeds and feedback produce identical
decisions.

### Initial exploration

Before applying the formula, the learner selects every action at least once.
This is necessary because `UCB(a)` is undefined when `N(a) = 0`, and it prevents
the learner from permanently ignoring an unobserved retrieval depth. The order
of this first pass is derived deterministically from the seed (using a
SHA-256 ranking per action). Without a seed, a private `random.Random` instance
creates the order; no global random state is used.

### Exploration versus exploitation

- A high `Q(a)` term exploits an action that has produced good rewards.
- A large `c * sqrt(ln(t) / N(a))` term gives an exploration bonus to actions
  that have been selected few times.
- As `N(a)` grows, the bonus shrinks and the average reward dominates.

The controller labels each decision as `initial_exploration`, `exploration`, or
`exploitation`. A decision is exploitation when the chosen action also has the
highest average reward; otherwise it is exploration.

## Reward updates

After feedback for action `a`:

```text
N(a)     <- N(a) + 1
sum(a)   <- sum(a) + normalized_reward
Q(a)     <- sum(a) / N(a)
t        <- sum(N(a))
```

Rewards are provided by the reward engine, not calculated by this module. The
default contract accepts finite rewards in `[0, 1]`. Rewards outside the
configured bounds, NaN, and infinity are rejected rather than silently clipped.
To use a different raw scale, configure `reward_bounds`, for example
`(0.0, 100.0)`, and set `normalize_rewards=True`. Accepted raw rewards are then
linearly mapped to `[0, 1]` for UCB. Both raw and normalized cumulative and
average statistics are retained.

## Persistence

`AdaptiveController` persists a JSON snapshot to
`artifacts/bandit_state.json` by default, or to a path supplied through
`state_path`. The snapshot contains the actions, selection counts, cumulative
normalized rewards, average rewards, cumulative raw rewards, total decisions,
random seed, exploration weight, reward bounds, normalization flag, exploration
order, and a state format version.

Saving validates the snapshot and writes to a temporary file before using
`os.replace` for atomic replacement. A restart loads the saved state and does not
reset the learner. Missing state creates a fresh learner. Malformed or
incompatible state raises `CorruptedStateError` or `StateVersionError` instead of
silently overwriting prior learning. Use `controller.reset()` only when a new
experiment is explicitly intended.

## Reproducibility

`seed` controls initial-exploration order and tie-breaking; seeded ordering is a
deterministic SHA-256 ranking, and an unseeded learner uses a private
`random.Random` instance. No global random state is used. Identical seeds and
identical feedback sequences therefore produce identical actions. The seed
and exploration order are also persisted. Use independent state files for
independent experiments:

```python
for seed in (1, 2, 3):
    controller = AdaptiveController(
        actions=[3, 5, 8],
        seed=seed,
        state_path=f"artifacts/bandit_state_seed{seed}.json",
    )
```

## Numerical example

Suppose the learner has made `t = 8` decisions with `c = 1.414`:

| Action | `N(a)` | `Q(a)` |
| ------ | ------ | ------ |
| 3      | 4      | 0.60   |
| 5      | 2      | 0.70   |
| 8      | 2      | 0.50   |

`ln(8) = 2.079`, so `sqrt(ln(8) / N(a))` is:

- action 3: `sqrt(2.079 / 4) = 0.721`, bonus `1.414 * 0.721 = 1.020`
- action 5: `sqrt(2.079 / 2) = 1.020`, bonus `1.414 * 1.020 = 1.442`
- action 8: `sqrt(2.079 / 2) = 1.020`, bonus `1.442`

Scores:

```text
UCB(3) = 0.60 + 1.020 = 1.620
UCB(5) = 0.70 + 1.442 = 2.142
UCB(8) = 0.50 + 1.442 = 1.942
```

Action `5` has the highest score and is selected. It has the best average reward
and still benefits from a meaningful exploration bonus because it has only two
observations.

## Integration

### Person 2: reward engine

The reward engine computes a numerical reward after a question is evaluated and
passes it to the controller. It should not be implemented by the bandit.

```python
selected_k = controller.select_action()
answer = rag_pipeline.run(question, top_k_rerank=selected_k)

reward = reward_engine.score(question, answer)  # Person 2's implementation
controller.record_feedback(action=selected_k, reward=reward)
```

`record_feedback` returns a `RewardOutcome(raw=..., normalized=...)` for the
caller's own logging. Invalid rewards raise `InvalidRewardError`.

### Person 3: adaptive RAG integration

Person 3 uses `controller.select_action()` as the number of final reranked
chunks:

```python
candidate_k = max(selected_k * 4, 30)
candidates = hybrid_retriever.retrieve(query, top_k=candidate_k)
ranked = cross_encoder_reranker.rerank(query, candidates, top_k=selected_k)
```

The candidate retrieval and reranking implementation are unchanged.

### Person 4: experimental evaluation

Use `controller.get_statistics()` for aggregate JSON-serializable statistics and
`controller.get_decision_log()` for per-decision records. Each decision contains
the decision number, selected action, mode, UCB scores, average rewards,
selection counts, raw reward, and normalized reward.

### Person 5: reward-hacking analysis

The decision log and the separate raw/normalized reward statistics make it
possible to compare the adaptive learner with a fixed baseline and inspect
whether reward patterns lead to pathological retrieval depths.

## Running the tests

The unit tests require only the Python standard library and pytest. They do not
call Groq, download Hugging Face models, or start a vector database.

```sh
pytest tests/unit/test_adaptive_bandit.py -q
```

The implementation lives in `src/docurag/adaptive/`:

- `ucb.py` - UCB1 learner and reward validation.
- `controller.py` - decision control, decision logging, and integration hooks.
- `state.py` - JSON schema, validation, and atomic persistence.
