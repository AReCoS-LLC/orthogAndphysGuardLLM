# Live-LLM benchmark: Anthropic claude-sonnet-4-6 (2026-12-28 02:50 UTC)

First live run of `benchmarks/live_frontier_llm_benchmark.py` (40 problems, unmodified), Orthog-PhysGuard v0.2.5.
Raw transcript: `live_frontier_anthropic_claude-sonnet-4-6_2026-12-27.json`.

Command:

```
python benchmarks/live_frontier_llm_benchmark.py --provider anthropic --model claude-sonnet-4-6 --max-retries 2 \
  --out benchmarks/results/live_frontier_anthropic_claude-sonnet-4-6_2026-12-27.json
```

Settings: temperature 0, max_tokens 160, at most 2 retries with verifier feedback.
40 problems = 4 domains × 10 (thermo/HVAC, mechanics/structures, electrical circuits, fluid systems) = 5 trap classes × 8.

| Model | Unverified single-shot | + Orthog-PhysGuard (≤2 retries) | Caught & fixed | Flagged unresolved | Guard p50 vs LLM p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `anthropic/claude-sonnet-4-6` | 40/40 (100.0%) | 40/40 (100.0%) | 0/0 | 0 | 3.38 ms vs 977.2 ms |

## Independent check against the reference equations

The harness counts any rejection by the verifier as a caught defect; it has no separate answer key. So each
first-attempt equation was also compared symbolically (SymPy) with the problem's `canonical_equation`:

| | Count |
| :--- | :---: |
| Model answers equivalent to the reference equation | 40/40 |
| Real model errors | 0 |
| Errors caught by Orthog-PhysGuard | 0 |
| Errors missed by Orthog-PhysGuard | 0 |
| Correct answers falsely flagged | 0 |
| Retry calls | 0 |

Tokens: 7,795 input, 858 output (about $0.04 at $3/$15 per 1M tokens).

## What this shows and what it does not

- On these 40 problems the model made no errors, so this run does **not** test whether the verifier catches
  real LLM mistakes. It does show the verifier accepted 40/40 correct live answers (no false rejections on
  free-form model output) and added about 3.4 ms per check against about 1 s of model latency.
- The prompts name every variable with its unit and some state the trap outright (for example "NOT unscaled
  I_ma"), which makes them easy for a current frontier model. A test of real error-catching needs harder or
  less-guided problems, or a weaker model; neither the problems nor the rules were changed for this run.
- Newer models (`claude-sonnet-5-6`, `claude-haiku-5-5`) reject `temperature` and return a thinking block
  first, so the harness as written cannot run them; `claude-sonnet-4-6` was used without changing the harness.
