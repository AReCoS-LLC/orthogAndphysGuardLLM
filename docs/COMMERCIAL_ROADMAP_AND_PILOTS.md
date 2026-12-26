# Orthog-PhysGuard Commercial Roadmap, Flagship Workflow & 6-Week Joint Evaluation Program

> **Note on Targets:** The milestones and quantitative thresholds below are **proposed product and commercialization targets** intended to be refined jointly with external evaluation partners — never claimed as already achieved before independent external data exists.

**Product Owner:** Ahmed Hussein — AReCoS LLC (`info@arecos.net` · [https://arecos.net](https://arecos.net))  
**Release Baseline:** Orthog-PhysGuard `v0.2.4` (Ruleset `2026.12.v1`)

---

## Milestone 1 — Flagship Customer Workflow: Pre-Approval Verification of AI-Generated Engineering Calculations

**Application:** Deterministic pre-approval gate positioned **between an AI engineering assistant/agent and a reviewing engineer (P.E. / lead engineer)** before calculations are signed off or forwarded to CAD/FEA/equipment sizing.

- **Runnable Reference Implementation:** [`examples/pre_approval_workflow.py`](../examples/pre_approval_workflow.py)
- **Inputs (agreed with partner):**
  1. Raw natural-language engineering prompt / design requirement,
  2. Structured or Stage-0-extracted variable, unit, assumption, and component-role context,
  3. Candidate AI-drafted equation(s) or calculation sheet (`.py`, `.m`, `.tex`, `.md`, JSON, REST, or MCP).
- **Serious Error Categories Blocked Before Sign-Off:**
  1. Dimensional and unit-scale errors (`W` vs `W/m^2`, `kW` vs `W`, `mA` vs `A`, `MPa` vs `Pa`),
  2. Reference-convention errors (`degC^4`, `psig/psig` pressure ratios, missing ambient `p_atm`),
  3. Same-unit component-role swaps (`F_bolt` vs `F_tip` `[N]`, `Q_cond` vs `Q_evap` `[W]`, `I_b2` vs `I_b1` `[A]`),
  4. Domain physics breaches (2nd-Law Carnot COP ceiling, pump `eta_p > 1`, elastic yield `SF < 1`, CoolProp compressor entropy violations),
  5. Zero-numeric governing-law errors (missing `1/2`, `1/3`, `pi^2`, flipped signs, omitted Bernoulli terms, AMTD substituted for LMTD).
- **Acceptable False-Alarm Ceiling (proposed target to refine with partners):** `<= 2.0%` false rejections on valid calculations (separating Stage-0 extraction mistakes transparently from verifier behavior).
- **Outputs Delivered to the Approving Engineer:**
  - Stage-by-stage verdict (`VERIFIED` | `ERROR_DETECTED` | `DIMENSIONALLY_CONSISTENT_UNVERIFIED` | `MISSING_DEFINITIONS` | `UNSUPPORTED_EXPRESSION` | `TIMEOUT`),
  - Explicit `missing_context` & `unverified_aspects` checklist (never silently hiding missing assumptions or numbers),
  - Tamper-evident, print-to-PDF **SHA-256 Verification Certificate** carrying versioned `ruleset_version` + `ruleset_sha256`.

---

## Milestone 2 — Substantial Blind Benchmark (`>= 1,000` Independently Reviewed Problems)

- **Target:** `>= 1,000` real, independently reviewed problems across all four engineering domains (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`) covering:
  1. Real multi-step engineering calculations,
  2. Unfamiliar user symbol names,
  3. Incorrect or incomplete physical assumptions,
  4. Same-unit component-role swaps,
  5. Unsupported non-algebraic expressions (must refuse honestly).
- **Fair Baseline Isolation:** Every blind cohort is validated, SHA-256 sealed, and scored with [`evaluation_kit/blind_external_protocol/cohort_validator.py`](../evaluation_kit/blind_external_protocol/cohort_validator.py) against:
  - Actual installed competing tools (**SymPy CAS**, **Pint** when installed),
  - A conventional Python **`dict`-and-AST checker using identical 5-stage rules** (isolating external rule value from Clifford `Cl(N,0)` geometry), and
  - Complete **Orthog-PhysGuard**.

---

## Milestone 3 — End-to-End Multi-LLM Improvement on Withheld Customer Problems

- **Harness:** [`benchmarks/blind_external_eval_harness.py`](../benchmarks/blind_external_eval_harness.py) evaluates the full question-to-answer pipeline including Stage-0 extraction of variables, units, assumptions, and component roles across multiple model families (Claude, Gemini, OpenAI GPT, and open-weight models via Ollama/OpenRouter), and aggregates multi-model scorecards via `--compare-reports`.
- **Proposed Commercial Targets (to refine with evaluation partners):**
  - `>= 30%` relative reduction in serious calculation errors vs. unverified same-LLM single-shot baseline,
  - `>= 25%` reduction in blinded engineer review time using SHA-256 Verification Certificates,
  - `<= 2.0%` false-rejection ceiling on valid calculations with exact context,
  - Full disclosure of `extraction_induced_failures`, `unresolved_cases`, separated routine vs. Stage 5 latency, and total API retry cost.

---

## Milestone 4 — Dependable Production Behavior (Measured & Published)

- **Versioned Rules & Manifest:** Single-owner `RULESET_VERSION` + deterministic 64-hex `ruleset_sha256` exposed on every `VerificationReport`, SHA-256 certificate, `GET /health`, `GET /v1/rules`, and MCP `list_domains_and_units`.
- **Bounded Execution:** Hard deterministic guards on equation length (`4096` chars), token count (`1024`), AST nesting depth (`64`), batch size (`500` items), and HTTP request payload size (`1 MiB` → HTTP `413 Payload Too Large`).
- **Explicit Incomplete-Context Handling:** Never guesses missing symbols, missing numeric values, unconstrained same-unit bindings, or implicit sea-level ambient pressure (`p_atm_pa = 101325 Pa`); returns machine-readable `missing_variables`, `missing_context`, and `unverified_aspects`.
- **Published Runtime Telemetry:** Live measured CPU RAM, routine Stages 1–4 `p50`/`p95`/`p99` vs. opt-in Stage 5 symbolic `p50`/`p95`, concurrent HTTP `ThreadingHTTPServer` capacity (`C = 1, 4, 8, 16`), and total correction cost model in [`benchmarks/results/production_load_benchmark.json`](../benchmarks/results/production_load_benchmark.json).

---

## Milestone 5 — Independent Third-Party Reproduction

- **Target:** Independent reproduction without direct AReCoS assistance by (1) a **university engineering/AI research team** and (2) an **external engineering software team**, publishing their exact findings, limitations, and environment logs.
- **Clean-Room Instructions & Report Template:** [`docs/INDEPENDENT_REPRODUCTION_GUIDE.md`](INDEPENDENT_REPRODUCTION_GUIDE.md).

---

## Milestone 6 — Paid Pilots With Measurable Outcomes

- **Proposed Target:** `3` scoped paid pilots (`$5,000–$10,000` fixed-scope 6-week pilots) with `>= 2` conversions to continuing commercial licenses.
- **Mandatory Pilot Outcome Scorecard (documented for every pilot):**
  1. Serious calculation errors prevented (by category),
  2. Blinded engineer review minutes saved per calculation package,
  3. Engineering integration hours (REST/Docker, MCP, Python SDK, or CI SARIF),
  4. Ongoing support requirements & custom-rule authoring time.

---

## Milestone 7 — External Adoption & 6-Week Joint Evaluation Offer (U.S. AI Providers & Engineering Software Companies)

- **Proposed Target:** `5` external teams actively using Orthog-PhysGuard, `>= 1` maintained integration inside another company's engineering workflow, and repeat usage across multiple months.
- **Standardized 6-Week Joint Evaluation Offer:**
  - **Weeks 1–2:** Agree on flagship workflow, serious error taxonomy, acceptable false-alarm ceiling, and seal a shared withheld problem set (`blind_pack_sha256`) + select publication tier (Named Case Study / Anonymized Entry / NDA Only via [`PARTNER_EVALUATION_AGREEMENT.md`](../evaluation_kit/blind_external_protocol/PARTNER_EVALUATION_AGREEMENT.md)).
  - **Weeks 3–4:** Integrate via zero-dependency MCP, REST/Docker, or Python SDK; run 3-arm end-to-end evaluation across target LLM(s) from raw question through Stage-0 extraction and bounded revision.
  - **Weeks 5–6:** Complete blinded engineer review timing, score against agreed Milestone 3 commercial targets, document limitations honestly, and deliver executive sign-off report (plus optional joint technical note).

**Contact:** `info@arecos.net` (Subject: `Orthog-PhysGuard 6-Week Joint Evaluation`).
