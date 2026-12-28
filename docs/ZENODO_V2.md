# Orthog-PhysGuard — Zenodo v2 Release Metadata (Record 25617324)

**Status:** READY FOR REVIEW — DO NOT UPLOAD UNTIL APPROVED. Every count and metric below has been traced to `python/orthog_physguard/` and `benchmarks/results/*.json` (decisions re-run on v0.2.5: `benchmarks/results/v025DecisionReproduction.md`) on branch `fix/paper-v025-zenodo-v2` (based on `main` @ `c051013`, `v0.2.5`).

## Version field
`v0.2.5`

## Title
Orthog-PhysGuard: Five-Stage Physical and Dimensional Verification of AI-Drafted Engineering Equations (v0.2.5)

## Description

Large language models increasingly draft engineering calculations, but they can silently produce equations with missing geometric factors, unscaled unit prefixes, gauge/affine temperature and pressure errors, swapped same-unit variables, omitted terms, and wrong prefactors (for example, kinetic energy written as m*v^2 without the factor 1/2). Orthog-PhysGuard is a deterministic, local verifier that checks each candidate equation in five stages: syntax, 7-dimensional SI units with scale/affine/gauge rules, numerical evaluation, domain rules (including CoolProp-backed refrigerant properties), and exact symbolic comparison against a curated set of 60 governing laws (paired with 176 built-in atomic units and offline-first authoritative external sources). It ships as a Python/C++17 SDK, REST API, Docker image, command-line tool, repository/LaTeX gate with SARIF 2.1.0 output, and a free 10-tool MCP plugin for Claude, Gemini and Codex.

Results on benchmark suites written by the author, in which known error types were deliberately planted into otherwise valid equations (unverified input equations as fixtures; raw JSON committed). The committed reports were generated with releases v0.2.0 to v0.2.4; re-running every deterministic suite on v0.2.5 reproduces every pass/fail decision exactly, and timings are from the committed runs:
- 64-case cross-domain suite: 64/64 correct decisions, versus 44/64 (68.8%) for a SymPy 1.14 CAS baseline; 1.96× faster than SymPy on average (2.71 vs. 5.30 ms; 3.73× faster at the median: p50 1.07 vs. 4.01 ms).
- 240-case multi-domain suite: 168/168 planted errors caught with 0 false rejections, versus 37.5% false rejections (24/64) for an integer-only SI checker and 77/168 missed errors for SymPy 1.14.
- 40-case symbolic governing-law suite (errors that pass a dimensional check; 40 cases drawn from 17 laws of the original 32-law core, now expanded to 60 laws): 40/40, versus 10/40 (25.0%) for dimensional analysis alone.
- 24-case HVAC-R suite (0/15 missed, 0 false rejections) and 16-case heat-transfer suite (0/10 missed, 0 false rejections): all planted errors caught, no false rejections; component ablations show which stage catches which error class.
- Routine checks (stages 1–4) add 1.50 ms at the median (1.07–1.81 ms across suites) and 253.1 KB peak memory in load telemetry; the opt-in symbolic stage adds 240.5 ms at the median in load telemetry (444.6 ms p50 on the 40-case Study E suite). The retry cost of USD 0.00127 per problem is an estimate under an assumed token-price model (USD 3 / USD 15 per 1M input/output tokens), not a measured bill.

Scope and limits:
- These are author-built suites with planted errors, not answers produced by current LLMs. A turnkey 40-problem harness for live Claude, Gemini, GPT and local models (benchmarks/live_frontier_llm_benchmark.py), and a blind external-partner evaluation protocol (evaluation_kit/blind_external_protocol/), are included; their results are not yet available.
- The verifier catches only the error classes it encodes. It does not catch wrong input values, wrong modelling assumptions, or results that are dimensionally and symbolically consistent but physically wrong.
- Accuracy comes from the deterministic syntax/units/symbolic engine. The Clifford-algebra Cl(N,0) representation is a separate, optional research track for model builders: in the internal ablation at K=6 unfamiliar clauses, the orthogonal-subspace variant (93.23% ± 1.48%) was less accurate than Hadamard/HRR (99.22% ± 1.35%) and non-orthogonal (96.62% ± 3.63%) variants, though more stable than the unstructured baseline (84.51% ± 15.41%); all neural variants fall to 33–47% when clauses are reordered.

New since v1 (v0.2.2 → v0.2.5): governing-law catalogue expanded to 60 laws and 176 built-in atomic units (including HVAC-R and electrical commissioning); optional lookup against authoritative sources (BIPM 2022 SI prefixes, NIST CODATA 2022 355 constants, UCUM v2.3, QUDT, Wikidata), offline-first and fail-closed; repository/code/LaTeX physics gate with SARIF 2.1.0 output, GitHub Action and pre-commit hook; versioned rulesets (2026.12.v2), bounded execution and load telemetry; pinned benchmark lockfile (requirements-benchmarks.lock.txt) with a one-command reproducer (reproduce_benchmarks.py); live-LLM benchmark harness and blind external evaluation protocol.

Source code, evaluation kits, benchmarks and raw JSON results: https://github.com/AReCoS-LLC/orthogAndphysGuardLLM
Interactive studio and free plugin: https://arecos-llc.github.io/orthogAndphysGuardLLM/

## Changelog line (in description or version notes)
v2 (v0.2.5) supersedes v1 (v0.2.2): adds authoritative unit/constant sources (BIPM SI, NIST CODATA 2022, UCUM v2.3, QUDT, Wikidata), 60-law / 176-unit catalogue, repository physics gate, versioned rulesets and bounded execution, reproducibility lockfile and evaluation protocols; clarifies that benchmark suites use author-planted errors (unverified input equations as fixtures) and that verifier accuracy comes from the deterministic engine rather than the Clifford representation.

## Upload file (ONLY)
- `paper/OrthogPhysGuard_Preprint_2026.pdf` (rebuilt from `paper/orthog_physguard_v022.tex` for `v0.2.5`, December 27, 2026) — **ONLY** this file.
