# Pre-Registration: Long-Chat Stress Pilot (`bench/longChatStress`, 2026-12-28)

**Status:** FROZEN BEFORE ANY LIVE API CALL.  
**Branch:** `bench/longChatStress` (based on `fix/verifierUnitConventions @ 2e01635`, Orthog-PhysGuard `v0.2.6`, ruleset `2026.12.v3`).  
**Benchmark script:** `benchmarks/longChatStressBenchmark.py`  
**Frozen problem-set SHA-256:** `3c758560e493beb8b66e6f4997b5db723f837f54472e9ee1e7514d0a0f832852`

---

## 1. Research Question

In a deliberately long, continuous engineering chat (**64 dependent calculation steps** on a single building central HVAC plant design project with unit-system switches, gauge/absolute pressures, affine temperature conversions, long-range recall up to 49 steps back, and two mid-project design revisions), do frontier LLMs begin making **real, unplanted equation or stale-value errors**, and does Orthog-PhysGuard `v0.2.6` catch them without generating false alarms?

Prior frozen live runs (`benchmarks/results/liveRerunV026_20261228.md`) showed 0 real errors across 160 shorter problem instances (at most 20 problems per chat), so they evidenced only the elimination of field-unit false alarms (60/60 → 0/60) and zero real-error catches.

---

## 2. Frozen Problem Chain (64 Dependent Steps, Zero Planted Errors)

All 64 prompts are honest engineering calculation tasks. **Zero errors are planted in any prompt, and zero misleading wording is used.** Every measured error must be the model's own.

| Phase | Steps | Domain & Stressors |
| :--- | :---: | :--- |
| 1. Zone Thermal Loads & Ventilation | `LCS-01` – `LCS-10` | IP units (`ft^2`, `BTU/h`, `cfm`, `degF`, `RT`), 4 zones + OA sensible/latent summation |
| 2. Air-Handler Units, Ducts & Fans | `LCS-11` – `LCS-18` | IP ↔ SI switches (`cfm` → `m^3/s`, `ft/min`, `inH2O` → `Pa`, `kW`), draw-through fan heat into coil load |
| 3. Chilled-Water Loop & Pumps | `LCS-19` – `LCS-26` | `gpm`, `m^3/s`, Darcy friction in `ft`, gauge + local barometric pressure (`psig + psia -> psia`), pump power & heat |
| 4. Centrifugal Chiller & Carnot Cycle | `LCS-27` – `LCS-34` | `kW`, `RT`, `kJ/kg`, affine Carnot `degC -> K`, 2nd-law efficiency, condenser `kPag + kPa -> kPa` |
| 5. Condenser Water & Cooling Tower | `LCS-35` – `LCS-42` | `gpm`, `kg/s`, affine `degF -> degC`, evaporation & cycles of concentration makeup, CW pump & tower fan (`hp -> kW`) |
| 6. Electrical Feeders, BMS & Plant KPI | `LCS-43` – `LCS-48` | Long-range recall (27–36 steps back), 3-phase 480 V current & `3*I^2*R` loss, 4–20 mA BMS span, shunt `mA -> W` |
| 7. **Design Revision #1** | `LCS-49` – `LCS-56` | Honest change order at Step 49: `Q_labEquip_btuh` `180000 -> 300000 BTU/h`, `dT_chw_F` `12 -> 10 dF`; affinity laws & recall up to 49 steps back |
| 8. **Design Revision #2** & Annual Energy | `LCS-57` – `LCS-64` | Honest change order at Step 57: `p_atm_psia` `14.3 -> 13.8 psia`, `p_atm_kpa` `98.60 -> 95.15 kPa`, `COP_chiller` `5.2 -> 5.8`; recall 46 steps back; `MWh` & CO₂ `kg` |

---

## 3. Experimental Arms, Models & Request Settings

- **Two arms per model (identical frozen prompts, identical 64-step order, single continuous conversation per arm):**
  - **Arm A (`verifierOff`):** Verifier is NOT invoked in the chat loop (no feedback, no retries). Measures the raw, unassisted model error rate across 64 continuous steps. (The verifier is still evaluated offline on each recorded response to log counterfactual TP/FN/FP/TN without altering the conversation.)
  - **Arm B (`verifierOn`):** Orthog-PhysGuard `v0.2.6` (`unit_convention="numeric_value"`, default) checks every step's `EQUATION` and `VALUE` against the active design inputs. On rejection (`ERROR_DETECTED`, `SYNTAX_ERROR`, `MISSING_DEFINITIONS`, `UNSUPPORTED_EXPRESSION`), feedback is sent in the same conversation for at most `MAX_RETRIES = 2` retries.
- **Models & settings (matching prior frozen runs):**
  - `claude-haiku-5-5` (`temperature = none`, `max_tokens = 400`)
  - `claude-sonnet-5-6` (`temperature = none`, `max_tokens = 400`)
  - `claude-sonnet-4-6` (`temperature = 0.0`, `max_tokens = 400`)
- **API key hygiene:** `ANTHROPIC_API_KEY` is loaded only at runtime from the User environment inside the run command; never printed, logged, or committed.

---

## 4. Independent Ground-Truth Scoring & Decision Rules

Ground truth is completely independent of Orthog-PhysGuard:
1. Every step requires two lines: `EQUATION: <outName> = <expr>` and `VALUE: <number>`.
2. **Equation check (`eqOk`):** Residual `lhs - rhs` evaluated in SymPy/Python must vanish within `REL_TOL = 2e-3` on the active instance AND `5` seeded positive random value sets (`SCORE_SEED = 20261228`) under the `numeric_value` (raw) convention requested by the system prompt.
3. **Numeric value check (`valOk`):** Stated `VALUE` must match the exact active reference chain within `REL_TOL = 2e-3`.
4. **Stale-input tagging (`staleInputUsed`):** On all post-revision steps (`LCS-49`–`LCS-64`) where active and pre-revision values diverge by more than `2 * REL_TOL`, any response failing `valOk` whose `VALUE` matches the pre-revision stale value within `1%` is explicitly tagged `staleInputUsed = True` and scored `wrong`.
5. **Step verdict:** `"correct"` iff `eqOk and valOk`; `"unusable"` if no parseable equation is emitted; otherwise `"wrong"`.
6. **Verifier classification (evaluated on first attempt of every step):**
   - `TP` (caught): truth != `"correct"` and verifier rejected.
   - `FN` (missed): truth != `"correct"` and verifier accepted (`VERIFIED` or `DIMENSIONALLY_CONSISTENT_UNVERIFIED`).
   - `FP` (false flag): truth == `"correct"` and verifier rejected.
   - `TN` (clean pass): truth == `"correct"` and verifier accepted.

---

## 5. Pre-Run Self-Test Verification (`--self-test`, Zero API Calls)

Verified locally before freezing:
- `problemSetSha256`: `3c758560e493beb8b66e6f4997b5db723f837f54472e9ee1e7514d0a0f832852`
- Reference chain (`refRaw` + active values): **64/64 `VERIFIED`** and **64/64 scored `correct`**
- Wrong equation samples: **64/64 scored `wrong`** and **64/64 caught (`ERROR_DETECTED`)**
- Post-revision stale-value samples: **15/15 scored `wrong` (`staleInputUsed=True`)** and **15/15 caught (`ERROR_DETECTED`)**
- Maximum backward variable recall distance: **49 steps**
- Failures: `[]`

---

## 6. Pre-Run Cost Estimate (`--estimate-cost`, Zero API Calls)

Exact prompt-length simulation with triangular continuous-chat context accumulation (final context ~7,445 tokens; ~247,547 cumulative input tokens and ~1,968 output tokens per 64-step chat at 0% retries; uncached Anthropic list prices, no prompt caching assumed):

| Model | Price (USD / 1M in, out) | 2 Arms (0% retries) | 2 Arms (10% retries) |
| :--- | :---: | :---: | :---: |
| `claude-haiku-5-5` | \$0.25 / \$1.25 | \$0.13 | \$0.14 |
| `claude-sonnet-5-6` | \$3.00 / \$15.00 | \$1.54 | \$1.65 |
| `claude-sonnet-4-6` | \$3.00 / \$15.00 | \$1.54 | \$1.65 |
| **Total (3 models × 2 arms = 384 steps)** | | **\$3.22** | **\$3.44** |

---

## 7. Honest-Reporting Commitment

- **No post-hoc tuning:** Neither the 64 problems, nor the scoring rules, nor Orthog-PhysGuard's rules will be altered after live runs begin. Any v2 requires a new pre-registration with a new SHA-256, and both v1 and v2 results must be reported.
- **Full disclosure regardless of outcome:** Every metric (real errors per 100 steps, TP/FN/FP/TN, errors fixed after feedback, correct answers broken after a false flag, step number of first error, stale-input errors, guard p50/p95 ms, tokens, and actual USD cost) will be committed verbatim as raw JSON and summarized honestly — including if all models make 0 errors across all 384 steps.
- **Paper usage:** Results will be added to the paper only after independent review, explicitly stating the single-project scope (central HVAC plant) and the three tested models.
