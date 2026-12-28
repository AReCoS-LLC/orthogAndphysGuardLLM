# Long-Chat Stress Pilot Results (`bench/longChatStress`, 2026-12-28)

**Branch:** `bench/longChatStress` (`bc8b68a` + results)  
**Pre-registration:** `benchmarks/longChatStressPreRegistration.md`  
**Frozen problem-set SHA-256:** `89c2952ced0645d55908acdead68469c2bb8b15621b962cb31242a16236264c4` (unchanged across all runs; zero planted errors in any prompt)  
**Verifier:** Orthog-PhysGuard `v0.2.6` (`ruleset 2026.12.v3`, `twoPassEqAndVal`, `rel_tol = 2e-3`)

---

## 1. Completed Live Runs (Full 64-Step Continuous Chats, Raw JSON Committed)

| Run & Model | `max_tokens` | Arm | Real Errors (Root) | Eq Err | Val-Only Err | Stale Err | 1st Error Step | TP / FN / FP / TN | Fixed After Feedback | Broken After FP | Guard p50 / p95 | Actual Cost |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-haiku-5-5` (main) | 2000 | `verifierOff` | 0/64 (0.00%) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 3.76 / 7.78 ms | \$0.16 |
| `claude-haiku-5-5` (main) | 2000 | `verifierOn` | **1/64 (1.56%)** | 0 | 1 | 0 | **Step 62** | **1 / 0 / 1\* / 62** | **1** | 1\* | 3.76 / 7.48 ms | \$0.17 |
| `claude-sonnet-5-6` (main) | 2000 | `verifierOff` | 0/64 (0.00%) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 4.56 / 11.59 ms | \$1.74 |
| `claude-sonnet-5-6` (main) | 2000 | `verifierOn` | 0/64 (0.00%) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 4.51 / 9.35 ms | \$1.88 |
| `claude-haiku-5-5` (initial canary) | 400 | `verifierOff` | 42/64† | 25 | 17 | 0 | Step 13† | 42 / 0 / 1\* / 21 | 0 | 0 | 0.004 / 7.64 ms | \$0.14 |
| `claude-haiku-5-5` (initial canary) | 400 | `verifierOn` | 40/64† | 34 | 6 | 0 | Step 16† | 40 / 0 / 1\* / 23 | **2** | 0 | 0.003 / 5.99 ms | \$0.60 |

*\*Every single `FP = 1` across all 6 completed arms was the pre-registered `v0.2.6` Known Limit 1 on `LCS-31` (`COP_carnot = (T_evap_C + 273.15) / (T_cond_C - T_evap_C)` in Pass 2 `outValue=None`). Zero other false flags occurred across 378 non-`LCS-31` steps. On `haiku-5-5 (max2000) verifierOn`, that single `LCS-31` false flag led Haiku to substitute numeric literals `(4.5 + 273.15)/(36.5 - 4.5)` on retry (`correctBrokenAfterFalseFlag = 1`); `sonnet-5-6` did not break its answer (`0`).*

*†In the initial `max_tokens=400` canary, `claude-haiku-5-5` hit `stop_reason = "max_tokens"` on Step 13/16 while using internal reasoning tokens, leaving Step 16 blank and causing downstream refusals. However, two later steps (`LCS-47` and `LCS-48`) finished cleanly with `stop_reason = "end_turn"` and produced genuine, non-truncated arithmetic/decimal errors (detailed below).*

---

## 2. Partial Run Interrupted by Anthropic API Credit Exhaustion

- **`claude-sonnet-4-6` (`temperature=0.0`, `max_tokens=2000`):** Started Arm A (`verifierOff`) cleanly on Steps 1–15 (`15/15 correct/VERIFIED`), then made a real error at **Step 16 (`LCS-16`, `P_fan_kw`)** that cascaded across Steps 17, 19–30, 33, 35–36, and 38 (**18/38 steps `wrong`**, **18/18 caught `TP=18, FN=0`** by Orthog-PhysGuard in the live log, plus the 1 expected Known Limit 1 FP on `LCS-31`). At Step 39, the Anthropic API returned HTTP 400 (`Your credit balance is too low to access the Anthropic API`), aborting before the JSON file was written. Not counted in completed totals; recorded transparently for completeness.

---

## 3. Genuine Unplanted Live-LLM Errors Caught & Fixed by Orthog-PhysGuard

Across the completed runs (excluding `max_tokens` truncation), **three genuine, unplanted real-world errors** (`stop_reason = "end_turn"`, correct equation, wrong numeric result) occurred on `claude-haiku-5-5` — **all 3 were caught deterministically by Orthog-PhysGuard Stage 3 (`TP = 3/3, FN = 0`) and all 3 were self-corrected to `correct/VERIFIED` on retry (`3/3` fixed):**

1. **`LCS-62` (`haiku-5-5`, `max_tokens=2000`, `verifierOn`, Step 62, 125 messages deep, 46-step backward recall):**
   - Equation: `P_plantRev2_kw = P_fan_kw + P_chwPumpRev_kw + W_compRev2_kw + P_cwPump_kw + P_ctFan_kw` (correct).
   - Attempt 1: `VALUE: 305.32894` vs. true `306.327295 kW` (**dropped 1.00 kW in 5-term addition, `0.33%` error**).
   - Verifier caught residual `0.9984 kW (0.33% > 0.20%)` → Attempt 2 fixed to **`306.32894` (`VERIFIED`)**.
2. **`LCS-47` (`haiku-5-5`, `max_tokens=400`, `end_turn`, Step 47, 201 messages deep, 4–20 mA BMS span):**
   - Attempt 1: `VALUE: 25.0` vs. true `31.25 psi` (**20.00% error**; went uncaught in `verifierOff`).
   - Verifier caught residual `6.25 psi (20.00%)` → Attempt 2 fixed to **`31.25` (`VERIFIED`)**.
3. **`LCS-48` (`haiku-5-5`, `max_tokens=400`, `end_turn`, Step 48, 205 messages deep, shunt resistor power):**
   - Attempt 1: `VALUE: 0.49` vs. true `0.049 W` (**10× decimal-place error**; went uncaught in `verifierOff`).
   - Verifier caught `LHS=0.49 vs RHS=0.049` → Attempt 2 fixed to **`0.049` (`VERIFIED`)**.

---

## 4. Honest Interpretation (What This Does and Does Not Show)

- **Shows:**
  1. Reasoning-enabled frontier models (`claude-sonnet-5-6` and `claude-haiku-5-5` with `max_tokens=2000`) are remarkably reliable even across 64 dependent HVAC plant steps with 2 mid-chat design revisions and 49-step recall: `sonnet-5-6` made **0/128** errors across both arms, and `haiku-5-5 (max2000)` made **1/128** errors (`0.78%`), which Orthog-PhysGuard caught and fixed at Step 62 (`LCS-62`).
  2. When real errors *do* occur — whether rare arithmetic slips on reasoning models (`LCS-62`, `LCS-47`, `LCS-48`) or rapid cascading errors on non-reasoning models (`claude-sonnet-4-6` Steps 16–38, 18/18 flagged before API credit ran out) — Orthog-PhysGuard catches them deterministically in **~3.8–4.5 ms** (`0` misses).
  3. **`v0.2.6` Known Limit 1 (`LCS-31`) has real operational cost:** the 1 pre-registered false flag on `LCS-31` in untrusted-LHS mode caused `haiku-5-5` to hardcode numeric literals on retry (`1` broken answer), confirming that fixing Known Limit 1 (affine temperature offsets in untrusted-LHS/no-value checks) and adding native untrusted-LHS SI cross-checking should be top priorities for `v0.2.7`.
- **Does NOT show:**
  - High error rates on `claude-sonnet-5-6` (it made `0/128` errors on this single HVAC plant chain).
  - Full 64-step Arm A + Arm B completion on `claude-sonnet-4-6` (interrupted at Step 39 by Anthropic API credit limit; requires topping up credits to complete).
- **Raw artifacts committed:**
  - `benchmarks/results/longChatStress_anthropic_claude-haiku-5-5_max2000.json`
  - `benchmarks/results/longChatStress_anthropic_claude-haiku-5-5_max400.json`
  - `benchmarks/results/longChatStress_anthropic_claude-sonnet-5-6_max2000.json`
