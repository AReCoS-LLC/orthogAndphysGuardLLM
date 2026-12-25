# Blind External-Engineer Evaluation Protocol (Orthog-PhysGuard v0.2.3)

This protocol defines an independent, end-to-end empirical evaluation of Orthog-PhysGuard using **real engineering problems supplied and reviewed by practicing engineers outside AReCoS LLC** — eliminating author bias, synthetic-fixture bias, and pre-cleaned-input bias.

---

## 1. Blind Problem Sourcing & Cryptographic Seal

1. **External authorship:** Problems are contributed by practicing engineers or engineering AI teams outside AReCoS across HVAC-R / thermal, structural / mechanical, electrical circuits, or fluid systems (minimum 20–50 real problems per cohort; sanitized of proprietary customer identifiers).
2. **Submission format:** Contributors populate [`submission_template.json`](submission_template.json) with:
   - Raw natural-language engineering question (`question`),
   - Reference ground-truth equation (`reference_equation`),
   - Ground-truth context (`variables`, `units`, `values`, `assumptions`, `role_bindings`, `role_slot_constraints`, optional `governing_law`),
   - Baseline unassisted human engineer review time (`baseline_human_review_min`).
3. **SHA-256 lock:** Before any LLM executes on the cohort, the harness computes and logs `blind_pack_sha256` on the canonical problem JSON so no problem or rubric can be tuned post-hoc.

---

## 2. Full End-to-End Pipeline (Including Context Extraction)

Because every deterministic verifier depends on structured context being right, this study **does NOT feed hand-curated variable JSON to the LLM arms**. Every problem starts from the raw natural-language question:

1. **Stage 0 — Structured Context Extraction:** Extract `{domain, variables, units, numeric values, assumptions, component role_bindings, role_slot_constraints, optional governing_law}` from the raw question.
   - Independently score `variable_recall`, `unit_accuracy`, `assumption_recall`, and `role_binding_accuracy` against the external engineer's ground truth.
   - Explicitly attribute downstream misses or false rejections caused by wrong extracted context to **`extraction_induced_failures`** (never hidden).
2. **Three Controlled Arms on the Exact Same LLM (identical model, temperature `0.0`, identical extraction context for Arms 2 & 3):**
   - **Arm 1 (`1_unverified_llm`):** Same LLM, single-shot, no verifier.
   - **Arm 2 (`2_dict_ast_same_rules`):** Same LLM + conventional Python `dict`-and-AST checker supplied with the **exact identical 5-stage engineering rules** (isolating external deterministic rule value from Clifford `Cl(N,0)`).
   - **Arm 3 (`3_complete_orthog_physguard`):** Same LLM + complete Orthog-PhysGuard workflow (extraction validation, 5-stage verifier, Clifford `Cl(N,0)` AST, structured diagnostic feedback, bounded revision loop `max_retries=2`, and tamper-evident SHA-256 Verification Certificate).

---

## 3. Nine Mandatory Reported Metrics

Every published blind evaluation report MUST publish all nine metrics per arm without cherry-picking:

| Metric | Definition |
| :--- | :--- |
| **1. Errors Caught** | First-pass ground-truth defective LLM outputs flagged by the verifier |
| **2. Missed Errors** | Ground-truth defective LLM outputs that passed undetected (with `extraction_induced_failures` itemized separately) |
| **3. False Rejections** | Ground-truth valid LLM outputs erroneously flagged (with extraction-caused false alarms itemized) |
| **4. Unresolved Cases** | Problems still failing after `max_retries = 2` (explicitly escalated rather than silently passed) |
| **5. Correction Success** | Fraction of caught first-pass defects that become ground-truth correct after diagnostic feedback |
| **6. Context Extraction Fidelity** | `variable_recall`, `unit_accuracy`, `assumption_recall`, and `role_binding_accuracy` from raw questions |
| **7. Separated Latencies** | `p50_extraction_ms`, `p50_llm_ms`, **`p50_routine_verify_ms` (Stages 1–4)**, **`p50_stage5_symbolic_ms` (opt-in SymPy)**, and **`p50_total_end_to_end_ms`** |
| **8. Retry & Extraction Cost** | Exact token usage and USD/problem at published provider pricing |
| **9. Blinded Engineer Review Time Saved** | Mean minutes saved per problem by external engineers reviewing blinded outputs with vs. without SHA-256 Verification Certificates |

---

## 4. Strict Separation of External Product Value vs. Differentiable Representation

- **Track 1 (External Verifier Product):** Judged on engineering coverage, diagnostic clarity, integration ergonomics (MCP, GitHub Action SARIF, `pre-commit`, `@physguard_verified`, REST/Docker), tamper-evident audit certificates, and the 9 metrics above (where Arm 2 vs. Arm 3 transparently verifies whether CPU rule parity holds).
- **Track 2 (Differentiable Orthogonal Representation — `Cl(N,0)` / Cayley `SO(K)`):** Evaluated **strictly separately** on open-weight neural binding, gradient-preserving structural memory, and BPE prefix-trie decoding benchmarks — never conflated with external verifier gains.

---

## 5. Run the Harness

```bash
# Deterministic 6-problem protocol & extraction-fault-injection sanity check (no API key)
python benchmarks/blind_external_eval_harness.py --self-test

# Live 3-arm blind evaluation on an external engineer cohort
ANTHROPIC_API_KEY=... python benchmarks/blind_external_eval_harness.py \
  --problems path/to/blind_cohort.json \
  --review-log path/to/blinded_review_times.json \
  --provider anthropic --model claude-sonnet-4-20250514 \
  --out benchmarks/results/blind_cohort_claude.json
```
