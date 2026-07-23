# Upstream issue audit

Audited against all nine closed issues in `kokolerk/TCOD` and arXiv v3 of the
paper on 2026-07-23. This table distinguishes code/configuration fixes from
artifacts that the repository cannot reconstruct.

| Issue | Finding | Status in this fork |
| --- | --- | --- |
| #1 preprocessing scripts | The benchmark builders and data files are required; B2F additionally needs successful expert actions. | Fixed. Builders are present and both ALFWorld and WebShop B2F reject missing expert actions. |
| #2 7B-RL checkpoint | The exact Qwen2.5-7B GRPO teacher used in Table 2 is not public. | External blocker. A proxy teacher can test the method but cannot exactly reproduce Table 2. |
| #3 solved | No actionable report. | No change required. |
| #4 model versions | Table 3 uses `Qwen/Qwen3-30B-A3B-Instruct-2507` as teacher and Qwen3 1.7B/4B students, without an SFT stage. | Documented; teacher evaluator defaults to the exact teacher. |
| #5 teacher success | Teacher SR depends on complete splits, temperature, episode horizon, and repeated sampling. | Fixed for the Table 3 teacher check: all 140 `valid_seen` tasks, temperature 0.4, and 30 environment steps. Local vLLM uses an engine-level seed of 42; the stateless remote evaluator deliberately does not reset seed 42 on every turn. |
| #6 precision | Despite the appendix saying BF16, the maintainer confirmed that the Trinity trainer actor used its FP32 default. | Fixed. All nine training configs explicitly set actor `model_dtype: fp32`; rollout/teacher inference remains BF16. |
| #7 WebShop environment | WebShop must be importable from the same environment as TCOD, without replacing TCOD's core package versions. | Fixed in setup documentation. |
| #8 environment bugs | ScienceWorld needed its role prompt and compact action/object lists; prompt overflow needed explicit handling; WebShop terminal status should not be conflated with strict success. | Fixed. Tests cover the prompt role, compact helpers, prompt truncation, and separate terminal/success/score metrics. |
| #9 ALFWorld context discrepancy | Table 3 used one self-contained message per turn with up to two prior observation/action pairs, not an accumulated chat; evaluation used all 140 tasks and a 4096-token response cap. | Fixed. All OPD/TCOD workflows use the bounded message from the second action onward, and the standalone evaluator implements the full protocol. |

The code path needed for the Qwen3 Table 3 teacher validation is fully covered.
The repository as a whole cannot be called an exact reproduction package for
Table 2 until its unpublished Qwen2.5-7B-RL teacher checkpoint is released.
