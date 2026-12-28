# Harder live-LLM benchmark: pre-registration (2026-12-27)

Written and committed **before any live model call**. The problem set, scoring rule and metrics below are
frozen; nothing is changed after results are seen. Code: `benchmarks/harderLiveLlmBenchmark.py`.

- Problem-set SHA-256 (the `Problem definitions` block, as printed by `--self-test`):
  `2d5c7b04ae78519441559089125c08e7a5afd3d3cab9beb17840837b6e1fd87f`
- Orthog-PhysGuard version under test: v0.2.5 (verifier, rules and domain packs unchanged).

## Why

The first live run (`results/live_frontier_anthropic_claude-sonnet-4-6_2026-12-27.md`) gave 40/40 correct
first answers on short, guided problems, so it did not test error-catching. This set is less guided and
closer to field work.

## Problems (20)

| Category | n | What makes it harder |
| :--- | :---: | :--- |
| `chain` | 10 | One closed-form answer that composes several steps (refrigeration cycle power, Darcy drop from flow, fan and pump electrical power, counterflow LMTD from four terminal temperatures, effectiveness-NTU, joist deflection from floor pressure and section, three-phase current, two-layer wall with films, RC charging energy). SI units. |
| `messyUnits` | 10 | Inputs in the units engineers receive: cfm, gpm, degF, psig, kPag, kPaa, mA, hp, ft^2, kJ/kg, L, degC, fpm, tons of refrigeration. |

Prompts give the variable names, units and input values. They never state the trap.

## Arms and models

- `independent`: each problem in its own request.
- `longChat`: all 20 problems in one conversation, in a fixed order (seed 2026), with retries in the same thread.
- Condition B: when the verifier rejects an answer, its feedback is sent back and the model retries (max 2).
- Models: `claude-sonnet-4-6` (temperature 0), `claude-sonnet-5-6` and `claude-haiku-5-5` (these reject
  `temperature`, so it is omitted and their runs are not repeatable). Max 2000 output tokens per call.

## Ground truth (independent of the verifier)

An answer is **correct** when `lhs - rhs` vanishes within relative tolerance 2e-3 on the instance values and
five seeded random value sets (seed 20261227), under **either** convention:

- `raw`: each variable is the plain number in its stated unit; conversion factors are written as literals.
- `quantity`: each variable is a physical quantity in coherent SI (gauge pressure becomes absolute, degF/degC
  become K, via `units.convert_value`).

Answers that do not parse, omit the unknown, or use undeclared symbols are counted as **unusable**, not as
physics errors.

## Verifier decision

The verifier is called on the instance values. An answer is **flagged** when its status is anything other than
`VERIFIED` or `DIMENSIONALLY_CONSISTENT_UNVERIFIED`.

## Metrics (per model, per arm, and per category)

First-attempt correct / wrong / unusable; true catches (wrong and flagged); misses (wrong and passed); false
flags (correct and flagged); final correct after retries; wrong answers corrected after feedback; correct
answers broken after a false flag; flagged unresolved; retry calls; tokens; p50 model and verifier latency.

## Known before any live call (from `--self-test`)

Recorded now so the results cannot be read selectively:

1. On all 10 `messyUnits` problems the verifier **rejects both correct reference answers**: the raw form with
   literal conversion factors and the plain physical-quantity form. It requires the same unit scale on both sides
   of `=` and does not credit numeric conversion factors. Expect false flags on most correct messy-unit answers.
2. It rejects gauge pressures in products and quotients (`psig`, `kPag`), including a correct compression ratio
   written with gauge readings plus atmospheric pressure.
3. When a gauge-pressure variable is followed by `* x / y`, it reports `Syntax error: Unexpected trailing token '/'`
   instead of its gauge-pressure message (parser bug).
4. The unit `F` is read as degrees Fahrenheit, not farads; this set uses `farad`.
5. On `chain` problems it verifies both reference answers (C06 returns `DIMENSIONALLY_CONSISTENT_UNVERIFIED`,
   counted as accepted) and rejects every planted trap equation.

## Cost cap

Estimated at most about $3 in total for the three models; runs stop on any non-transient API error.
