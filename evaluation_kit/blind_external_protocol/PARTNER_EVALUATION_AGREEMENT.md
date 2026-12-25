# External Engineering AI Team Evaluation Charter & Publication Agreement

**Program:** Blind External Evaluation of Orthog-PhysGuard (`v0.2.3`)  
**Coordinator:** Ahmed Hussein — AReCoS LLC (`info@arecos.net` · [https://arecos.net](https://arecos.net))

We are recruiting **3–5 external engineering AI teams and practicing engineering groups** (HVAC-R / thermal, mechanical / structural, electrical / power, fluid / process, or CAE copilot builders) to evaluate Orthog-PhysGuard on **real, previously unseen problems from your own workflows** under pre-agreed success criteria.

---

## 1. How the 2-Week Blind Evaluation Works

1. **You supply 20–50 sanitized real engineering problems** using [`submission_template.json`](submission_template.json) (AReCoS does not tune rules on the blind cohort; problems are locked with a SHA-256 digest before execution).
2. **End-to-end 3-arm test on your chosen LLM** (`benchmarks/blind_external_eval_harness.py`):
   - **Arm 1:** Your LLM without verification (single-shot).
   - **Arm 2:** Same LLM + conventional `dict`-and-AST checker with identical 5-stage rules.
   - **Arm 3:** Same LLM + complete Orthog-PhysGuard workflow (from raw question through context extraction, verification, diagnostic feedback, bounded revision, and tamper-evident SHA-256 certificates).
3. **Blinded engineer review:** One or more engineers on your team review a blinded subset of outputs and log review minutes with vs. without Orthog-PhysGuard audit reports.

---

## 2. Agreed Success Criteria (Agreed Upfront Before Running)

Teams select or customize their target thresholds prior to execution:

| Criterion | Recommended Target Threshold | Measured Field |
| :--- | :--- | :--- |
| **Defective-Output Catch Rate (given valid context)** | `>= 90%` of in-scope unit/scale/domain/role/law defects caught | `errors_caught / (errors_caught + missed_errors)` |
| **False-Rejection Ceiling (on valid equations)** | `<= 2%` (excluding documented Stage-0 extraction mistakes) | `false_rejections` |
| **First-Pass Defect Self-Correction Rate** | `>= 75%` fixed within `<= 2` retries | `correction_success_pct` |
| **Honest Boundary Escalation** | `100%` of unsupported calculus / undefined symbols escalated, never silently passed | `unresolved_cases` + audit transcript |
| **Routine Verifier Latency Overhead** | `< 10 ms` p50 routine Stages 1–4 (`< 2%` of LLM latency) | `p50_routine_verify_ms` |
| **Engineer Review Time Reduction** | `>= 25%` mean review minutes saved with SHA-256 audit reports | `mean_review_time_saved_min` |

---

## 3. Confidentiality & Publication Permission Options

Every participating team explicitly selects **one** publication tier before the study begins (no results are published without written sign-off):

- **[ ] Option A — Named Public Case Study (Preferred for Open Science):** Permission to publish the aggregate 9-metric comparison table, error-class breakdown, and team name/domain in the Orthog-PhysGuard repository, landing page, and technical report (raw proprietary problems remain private unless explicitly cleared).
- **[ ] Option B — Anonymized Public Benchmark Entry:** Permission to publish the complete 9-metric comparison table attributed generically (e.g., *"Industrial HVAC Equipment OEM, N=35 real problems"*), with all company identifiers and proprietary formulas withheld.
- **[ ] Option C — Private NDA Pilot Only:** Full confidentiality under mutual NDA (`$5,000–$10,000` fixed-scope Enterprise Evaluation Pilot); zero public disclosure.

---

## 4. How to Join

Email **`info@arecos.net`** with subject **`Orthog-PhysGuard Blind External Evaluation`** noting:
1. Your engineering discipline(s) and approximate problem count (`20–50`),
2. Your target LLM(s) (Claude, Gemini, GPT, or local open-weight model), and
3. Your preferred publication option (`A`, `B`, or `C`).
