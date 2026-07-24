# TCOD paper-reproduction checklist

This guide separates a paper-aligned comparison from a quick configuration
smoke test. Use the same model pair, data split, decoding settings, and loss
aggregation for OPD, TCOD-b2f, and TCOD-f2b.

See `ISSUE_AUDIT.md` for the issue-by-issue reproduction status and the one
remaining external artifact blocker.

## Model pairs

The example configs now use one default student per environment across all
three methods:

| Environment | Default student | Training steps |
| --- | --- | ---: |
| ALFWorld | `Qwen/Qwen2.5-3B-Instruct` | 250 |
| ScienceWorld | `Qwen/Qwen3-1.7B` | 250 |
| WebShop | `Qwen/Qwen3-1.7B` | 250 |

Override the pair without editing YAML:

```bash
export TCOD_STUDENT_MODEL=/path/to/student
export TCOD_TEACHER_MODEL=/path/to/teacher
```

The original Qwen2.5-7B RL teacher checkpoint used by the authors has not been
published. A GiGPO or independently trained teacher is a proxy and cannot
produce an exact Table 2 reproduction; record its checkpoint, training recipe,
and evaluation score explicitly.

For the cross-model Table 3 experiments, the maintainer identified the exact
teacher as `Qwen/Qwen3-30B-A3B-Instruct-2507`, with thinking disabled. The
published ALFWorld `valid_seen` teacher reference is 39.57% over all 140 tasks.
Use `alfworld/evaluate_teacher_openai.py` for a teacher-only check before
launching OPD.

## Prompt and precision invariants

- Qwen3 thinking mode is disabled for both student and teacher.
- Training rollouts use temperature 1.0; evaluation uses 0.4.
- Paper evaluation uses `max_tokens=4096`, `top_p=1.0`, `top_k=-1`, and
  `min_p=0`. The OpenRouter/WandB harness records the last two neutral values
  but omits them from the request because the provider does not declare those
  optional fields; its unfiltered defaults are equivalent. The 512-token
  training-rollout cap is intentionally distinct.
- A local vLLM server loads Qwen's generation config (`top_k=20`, `top_p=0.8`)
  unless the client overrides it. The local launcher uses
  `--send-neutral-sampling-parameters` to explicitly send the paper's
  `top_k=-1`, `top_p=1.0`, and `min_p=0` values.
- The paper's `seed=42` initializes one long-lived local vLLM engine. It is not
  a per-turn sampling argument. The stateless OpenRouter evaluator therefore
  omits `seed` rather than incorrectly resetting the RNG to 42 at every turn.
- The actor is initialized in FP32. vLLM rollout and teacher inference remain BF16.
- All methods use the same default token-mean loss aggregation.
- Each action is generated from one self-contained user message. It embeds the
  current state and at most the two latest observation/action pairs; the full
  chat transcript is not accumulated.
- A prompt-truncated response ends the episode with zero reward. It is never
  parsed as an action or sent to the environment.

## Data invariants

ALFWorld TCOD-b2f requires `train_expert.jsonl`, including a non-empty `actions`
field. The bundled seen, unseen, and hard evaluation splits contain 140, 134,
and 121 tasks respectively. Update their local game paths with
`alfworld_data/fix_game_paths.py`.

WebShop TCOD-b2f likewise requires one successful expert action sequence per
training task. Build it with `get_webshop_data.py --expert-trajectories ...`.
The workflow fails early if actions are absent. For evaluation, aggregate
`env_success`; `env_terminal` only means that the agent clicked a terminal
action, and `env_score` preserves the environment's continuous reward.

The enabled YAML evaluation blocks intentionally sample 10 tasks for a quick
smoke test. Do not report those samples as full benchmark results. WebShop's
standard test slice here has 100 tasks; evaluate complete ALFWorld and
ScienceWorld splits rather than changing the task pool between methods.

## Method comparison

Run the three configs for an environment with the same exported model pair and
seed. Keep the teacher frozen and use identical train/evaluation tasks. TCOD-b2f
and TCOD-f2b should differ from OPD only in temporal credit assignment, not in
model size, loss aggregation, prompt history, or expert-data availability.

The repository contains optional rollout-correction machinery, but it is not
enabled in these paper-method defaults. Treat enabling it as a separate
ablation rather than silently mixing it into one method.
