# Orthog-PhysGuard — Zenodo v2 Release Metadata (Record 25617324)

Status: READY FOR REVIEW — DO NOT UPLOAD UNTIL APPROVED. Every count and metric below is traced to python/orthog_physguard/ and committed benchmarks/results/ files on branch fix/verifierUnitConventions (v0.2.6, ruleset 2026.12.v3). Plain text below (no dollar signs, LaTeX, or backticks in the Zenodo fields).

## Version field
v0.2.6

## Title
Orthog-PhysGuard: Five-Stage Physical and Dimensional Verification of AI-Drafted Engineering Equations (v0.2.6)

## Description

Large language models increasingly draft engineering calculations, but they can silently produce equations with missing geometric factors, unscaled unit prefixes, gauge/affine temperature and pressure errors, swapped same-unit variables, omitted terms, and wrong prefactors (for example, kinetic energy written as m*v^2 without the factor 1/2). Orthog-PhysGuard (v0.2.6, ruleset 2026.12.v3) is a deterministic, local verifier that checks each candidate equation in five stages: syntax, 7-dimensional SI units with explicit numeric_value/quantity/auto unit conventions, affine temperature and gauge pressure algebra, numerical evaluation, domain rules (including CoolProp-backed refrigerant properties), and exact symbolic comparison against a curated set of 60 governing laws (paired with 176 built-in atomic units, BIPM C=coulomb and F=farad symbols, and offline-first authoritative external sources). It ships as a Python/C++17 SDK, REST API, Docker image, command-line tool, repository/LaTeX gate with SARIF 2.1.0 output, and a free 10-tool MCP plugin for Claude, Gemini and Codex.

Results on deterministic benchmark suites written by the author, in which known error types were deliberately planted into otherwise valid equations (unverified input equations as fixtures; raw JSON committed). The committed reports were generated with releases v0.2.0 to v0.2.4; re-running every deterministic suite on v0.2.5 and v0.2.6 reproduces every full-verifier pass/fail decision exactly, and timings are from the committed runs:
- 64-case cross-domain suite: 64/64 correct decisions, versus 44/64 (68.8%) for a SymPy 1.14 CAS baseline; 1.96x faster than SymPy on average (2.71 vs. 5.30 ms; 3.73x faster at the median: p50 1.07 vs. 4.01 ms).
- 240-case multi-domain suite: 168/168 planted errors caught with 0 false rejections, versus 37.5% false rejections (24/64) for an integer-only SI checker and 77/168 missed errors for SymPy 1.14.
- 40-case symbolic governing-law suite (errors that pass a dimensional check; 40 cases drawn from 17 laws of the original 32-law core, now expanded to 60 laws): 40/40, versus 10/40 (25.0%) for dimensional analysis alone.
- 24-case HVAC-R suite (0/15 missed, 0 false rejections) and 16-case heat-transfer suite (0/10 missed, 0 false rejections): all planted errors caught, no false rejections; component ablations show which stage catches which error class.
- Routine checks (stages 1-4) add 1.50 ms at the median (1.07-1.81 ms across suites) and 253.1 KB peak memory in load telemetry; the opt-in symbolic stage adds 240.5 ms at the median in load telemetry (444.6 ms p50 on the 40-case Study E suite). The retry cost of USD 0.00127 per problem is an estimate under an assumed token-price model (USD 3 / USD 15 per 1M input/output tokens), not a measured bill.

Frozen live-LLM verification runs (v0.2.6 vs. v0.2.5):
- Harder frozen suite (20 problems: 10 chained SI + 10 messy field units such as cfm, gpm, degF, psig, kW, mA; SHA-256 2d5c7b04...) across 3 Claude models (Haiku 5.5, Sonnet 5.6, Sonnet 4.6) x 2 arms (independent and continuous chat): 120/120 first answers correct, 0 false flags, 0 retries (USD 0.34 total API cost). Compared with v0.2.5 on the identical frozen problems, false flags on correct field-unit answers dropped from 60/60 to 0/60 and retry-broken answers dropped from 5 to 0.
- Original 40-problem live suite on Sonnet 5.6: 40/40 first answers correct (40/40 SymPy-equivalent to reference), 0 flags, guard p50 4.07 ms vs. LLM p50 1006.5 ms (USD 0.03; an earlier v0.2.5 run on Sonnet 4.6 also scored 40/40 with 0 real errors).
- Honest interpretation: no model made a real error across these 160 problem instances, so these live runs show no real error being caught. They show only that v0.2.6 eliminates field-unit false alarms. Error detection is evidenced only by planted errors: 40/40 adversarial traps, 8/8 wrong-conversion regressions, and the author-built suites above.

Scope and limits:
- The verifier catches only the error classes it encodes. It does not catch wrong input values, wrong modelling assumptions, or results that are dimensionally and symbolically consistent but physically wrong.
- Without numeric values, absolute affine conversions (such as T_K = T_C + 273.15) and single literals combining a conversion with a physical prefactor (such as 577.35 = 1000/sqrt(3)) are rejected (with values they verify), and a wrong conversion whose error ratio equals one of the equation's own literals (such as L_in = L_ft * 12 * 12) is accepted as a prefactor reading and reported unverified naming that literal (never VERIFIED).
- The included blind external-partner evaluation protocol (evaluation_kit/blind_external_protocol/) still has no collected results.
- Accuracy comes from the deterministic syntax/units/symbolic engine. The Clifford-algebra Cl(N,0) representation is a separate, optional research track for model builders: in the internal ablation at K=6 unfamiliar clauses, the orthogonal-subspace variant (93.23% +/- 1.48%) was less accurate than Hadamard/HRR (99.22% +/- 1.35%) and non-orthogonal (96.62% +/- 3.63%) variants, though more stable than the unstructured baseline (84.51% +/- 15.41%); all neural variants fall to 33-47% when clauses are reordered.

New since v1 (v0.2.2 -> v0.2.6): explicit ISO 80000-1 unit conventions (numeric_value default, quantity, auto) with fail-closed no-value residual checks and exact literal attribution eliminating all 60/60 field-unit false alarms; gauge-pressure algebra (p_g + p_atm and p_g * A valid while gauge ratios, powers, and ideal-gas uses stay rejected); exact affine temperature map; BIPM SI symbols C=coulomb and F=farad with local atomic+compound precedence over whole-expression external fallbacks; governing-law catalogue expanded to 60 laws and 176 built-in atomic units; optional offline-first fail-closed lookup against BIPM SI, NIST CODATA 2022 (355 constants), UCUM v2.3, QUDT, and Wikidata; repository/code/LaTeX physics gate with SARIF 2.1.0 output, GitHub Action and pre-commit hook; versioned rulesets (2026.12.v3), bounded execution and load telemetry; pinned benchmark lockfile (requirements-benchmarks.lock.txt) with one-command reproducer (reproduce_benchmarks.py); frozen live-LLM benchmark runs and blind external evaluation protocol.

Source code, evaluation kits, benchmarks and raw JSON results: https://github.com/AReCoS-LLC/orthogAndphysGuardLLM
Interactive studio and free plugin: https://arecos-llc.github.io/orthogAndphysGuardLLM/

## Changelog line (in description or version notes)
v2 (v0.2.6) supersedes v1 (v0.2.2): adds explicit numeric_value/quantity/auto unit conventions with exact no-value literal attribution (eliminating 60/60 field-unit false flags on frozen live-LLM runs), gauge-pressure algebra, BIPM C=coulomb and F=farad symbols, local compound-unit precedence over UCUM whole-expression fallback, authoritative unit/constant sources (BIPM SI, NIST CODATA 2022, UCUM v2.3, QUDT, Wikidata), 60-law / 176-unit catalogue, repository physics gate, versioned rulesets (2026.12.v3), reproducibility lockfile, and honest live-LLM results alongside clear scope limits.

## Upload file (ONLY)
paper/OrthogPhysGuard_Preprint_2026.pdf (rebuilt from paper/orthog_physguard_v022.tex for v0.2.6, December 28, 2026) — ONLY this file.
