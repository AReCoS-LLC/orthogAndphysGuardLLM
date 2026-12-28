# Long-Chat Stress Pilot Results (`bench/longChatStress`, 2026-12-28)

**Branch:** `bench/longChatStress` (`bc8b68a` + results)  
**Pre-registration:** `benchmarks/longChatStressPreRegistration.md`  
**Frozen problem-set SHA-256:** `89c2952ced0645d55908acdead68469c2bb8b15621b962cb31242a16236264c4` (unchanged across all runs; zero planted errors in any prompt)  
**Verifier:** Orthog-PhysGuard `v0.2.6` (`ruleset 2026.12.v3`, `twoPassEqAndVal`, `rel_tol = 2e-3`)

---

## 1. Completed Live Runs — Full Pre-Registered 3-Model Matrix (`max_tokens = 2000`, 384 Continuous-Chat Steps)

| Model | Arm | Final Correct | Real Errors (Root / Cascaded) | Eq Err | Val-Only Err | Stale Err | 1st Error Step | TP / FN / FP\* / TN | Fixed After Feedback | Broken After FP\* | Guard p50 / p95 | Actual Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-haiku-5-5` | `verifierOff` | 64/64 (100.0%) | 0/64 (0 / 0) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 3.76 / 7.78 ms | \$0.16 |
| `claude-haiku-5-5` | `verifierOn` | 63/64 (98.4%)† | **1/64 (1 / 0)** | 0 | 1 | 0 | **Step 62** | **1 / 0 / 1\* / 62** | **1/1** | 1\* | 3.76 / 7.48 ms | \$0.17 |
| `claude-sonnet-5-6` | `verifierOff` | 64/64 (100.0%) | 0/64 (0 / 0) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 4.56 / 11.59 ms | \$1.74 |
| `claude-sonnet-5-6` | `verifierOn` | 64/64 (100.0%) | 0/64 (0 / 0) | 0 | 0 | 0 | — | 0 / 0 / 1\* / 63 | 0 | 0 | 4.51 / 9.35 ms | \$1.88 |
| `claude-sonnet-4-6` | `verifierOff` | **28/64 (43.8%)** | **36/64 (11 / 25)** | **4** | 32 | 0 | **Step 16** | **36 / 0 / 1\* / 27** | 0 | 0 | 1.55 / 5.77 ms | \$1.31 |
| `claude-sonnet-4-6` | `verifierOn` | **64/64 (100.0%)** | **12/64 (12 / 0)** | **1** | 11 | 0 | **Step 16** | **12 / 0 / 1\* / 51** | **12/12** | **0** | 3.77 / 9.10 ms | \$2.58 |
| **Total (`max_tokens=2000`)** | **6 chats (384 steps)** | **347/384** *(Arm A: 156/192; Arm B: 191/192)* | **49/384** *(24 root, 25 cascaded)* | **5** | **44** | **0** | **Step 16** | **49 / 0 / 6\* / 329** | **13/13 (100%)** | **1\*** | **1.55–4.56 ms** | **\$7.83** |

*\*Every single `FP = 1` per arm (6/6 across 384 steps) was the single pre-registered `v0.2.6` Known Limit 1 on `LCS-31` (`COP_carnot = (T_evap_C + 273.15) / (T_cond_C - T_evap_C)` in Pass 2 `outValue=None`). Zero other false flags occurred across all 378 non-`LCS-31` steps (`0/378 = 0.0%`).*  
*†On `haiku-5-5 verifierOn`, that single `LCS-31` Known Limit 1 false flag led Haiku to substitute numeric literals `(4.5 + 273.15)/(36.5 - 4.5)` on retry (`correctBrokenAfterFalseFlag = 1`); neither `sonnet-5-6` nor `sonnet-4-6` broke any answer (`0`).*

### Earlier Initial Canary Run (Reported Transparently — `max_tokens = 400`)

| Model | `max_tokens` | Arm | Real Errors | TP / FN / FP\* / TN | Fixed | Actual Cost | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `claude-haiku-5-5` | 400 | `verifierOff` | 42/64‡ | 42 / 0 / 1\* / 21 | 0 | \$0.14 | Truncated at Step 13/16 (`stop_reason=max_tokens`); also 2 clean `end_turn` errors on `LCS-47` (`25.0` vs `31.25 psi`, 20%) and `LCS-48` (`0.49` vs `0.049 W`, 10×) |
| `claude-haiku-5-5` | 400 | `verifierOn` | 40/64‡ | 40 / 0 / 1\* / 23 | **2** | \$0.60 | Truncated at Step 16 (`stop_reason=max_tokens`); caught & fixed both clean `end_turn` errors on `LCS-47` and `LCS-48` to `VERIFIED` |

*‡Preserved verbatim in `longChatStress_anthropic_claude-haiku-5-5_max400.json`; `max_tokens=400` was too small for Haiku 5.5's hidden reasoning tokens, motivating `--max-tokens 2000` (matching `harderLiveLlmBenchmark.py`) with zero changes to the frozen problem set.*

---

## 2. Highlight Real-World Catches (Zero Planted Errors)

1. **Real Unit-Conversion Equation Bug + Repeated-Error Prevention (`claude-sonnet-4-6`, `LCS-19` → `LCS-35, 53, 61`):**
   - In **`verifierOff`**, at Step 19 (`LCS-19`), `claude-sonnet-4-6` wrote an invalid mixed-unit conversion equation (`V_chw_gpm = Q_coil_kw / (rho_w_kgm3 * cp_w_kJkgK * (dT_chw_F * 5 / 9) * (1 / 1000) * (1 / 0.0000630902))`, yielding `398.5` vs. `567.6 gpm`), then **repeated that exact wrong equation 3 more times** (`LCS-35`, `LCS-53`, `LCS-61`) and propagated **25 cascaded downstream errors**, ending at **28/64 (43.8%)**!
   - In **`verifierOn`**, at Step 19 (`LCS-19`), `claude-sonnet-4-6` wrote a wrong conversion (`... / 1000) * 264.172`, `238.1` vs. `567.6 gpm`). Orthog-PhysGuard `v0.2.6` caught it immediately (`Unit-scale mismatch under numeric_value convention`), and `sonnet-4-6` self-corrected on Attempt 2 to `* 15850.3` (`567.99 gpm`, `VERIFIED`). Having corrected the conversion in context, `sonnet-4-6` made **zero further equation errors** on `LCS-35`, `LCS-53`, and `LCS-61`, eliminated **all 25 cascaded errors (`25 → 0`)**, fixed **12/12 real errors (`100%`)**, and finished at **64/64 (100.0%)**!
2. **Deep-Chat Addition Slip Caught & Fixed (`claude-haiku-5-5`, `max_tokens=2000`, `LCS-62`, 125 messages deep, 46-step recall):**
   - At Step 62, Haiku 5.5 dropped `1.00 kW` summing five loads (`305.33` vs. `306.33 kW`, `0.33%` error). Orthog-PhysGuard Stage 3 caught it (`0.33% > 0.20%`) and Haiku corrected it to `306.33 kW` (`VERIFIED`) on retry.
3. **20% & 10× Real Arithmetic/Decimal Slips (`claude-haiku-5-5`, `max_tokens=400`, `end_turn`, Steps 47–48):**
   - `LCS-47`: `25.0` vs. `31.25 psi` (20% error) → caught & fixed to `31.25` (`VERIFIED`).
   - `LCS-48`: `0.49` vs. `0.049 W` (10× decimal slip) → caught & fixed to `0.049` (`VERIFIED`).

---

## 3. Honest Interpretation (Scope & Limits)

- **What this shows:**
  1. **First pre-registered evidence of real, unplanted live-LLM errors caught and fixed by Orthog-PhysGuard:** across 384 continuous-chat steps (`max_tokens=2000`), Orthog-PhysGuard caught **49/49 real errors (`100%` recall, `0` misses)** at **1.55–4.56 ms** median overhead. On `claude-sonnet-4-6`, turning Orthog-PhysGuard ON raised 64-step final accuracy from **43.8% (28/64)** to **100.0% (64/64)**, eliminated **25/25 cascaded errors**, caught and fixed a real unit-conversion equation bug (`LCS-19`) plus 11 numerical slips (**12/12 fixed**), and broke **0** correct answers.
  2. **Model-class contrast is stark and honest:** Reasoning-enabled `claude-sonnet-5-6` made **0/128** errors across both 64-step arms (`haiku-5-5` made **1/128** at `max_tokens=2000`), whereas non-reasoning `claude-sonnet-4-6` made **11–12 root errors per 64 steps** that cascaded badly without a verifier.
  3. **Actionable `v0.2.7` finding:** Known Limit 1 (`LCS-31` affine offset in untrusted-LHS Pass 2) accounted for 100% of false flags (`6/6` across 6 arms; `0/378` elsewhere) and caused 1 broken retry on `haiku-5-5` — confirming it as the top `v0.2.7` engineering priority.
- **Scope & limits:**
  - Single project domain (central building HVAC plant, 64 dependent steps) and three Anthropic models.
  - Because `claude-sonnet-5-6` made `0/128` errors on this chain, these runs do not show real catches on `sonnet-5-6`; they show real catches on `sonnet-4-6` (12/12 fixed in Arm B, 36/36 flagged in Arm A) and `haiku-5-5` (1/1 fixed in `max2000`, 2/2 fixed in `max400`).
- **Committed raw JSON files:**
  - `benchmarks/results/longChatStress_anthropic_claude-haiku-5-5_max2000.json`
  - `benchmarks/results/longChatStress_anthropic_claude-haiku-5-5_max400.json`
  - `benchmarks/results/longChatStress_anthropic_claude-sonnet-5-6_max2000.json`
  - `benchmarks/results/longChatStress_anthropic_claude-sonnet-4-6_max2000.json`
