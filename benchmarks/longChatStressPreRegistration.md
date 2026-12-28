# Pre-Registration: Long-Chat Stress Pilot (`bench/longChatStress`, 2026-12-28)

**Status:** FROZEN BEFORE ANY LIVE API CALL (Revision v1.1 after independent design audit, zero live calls run).  
**Branch:** `bench/longChatStress` (based on `fix/verifierUnitConventions @ 2e01635`, Orthog-PhysGuard `v0.2.6`, ruleset `2026.12.v3`).  
**Benchmark script:** `benchmarks/longChatStressBenchmark.py`  
**Frozen problem-set SHA-256:** `89c2952ced0645d55908acdead68469c2bb8b15621b962cb31242a16236264c4`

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

## 3. Experimental Arms, Verifier Invocation, Models & Request Settings

- **Two arms per model (identical frozen prompts, identical 64-step order, single continuous conversation per arm):**
  - **Arm A (`verifierOff`):** Verifier is NOT invoked in the chat loop (no feedback, no retries). Measures raw, unassisted model error rate (both total ground-truth errors and root-only errors excluding pure downstream cascades).
  - **Arm B (`verifierOn`):** Orthog-PhysGuard `v0.2.6` (`unit_convention="numeric_value"`, `rel_tol = 2e-3` aligned with scorer) runs in **two-pass untrusted-LHS forward mode (`twoPassEqAndVal`)** on every step:
    1. Pass 1 (`outName` = LLM's `VALUE:` + active inputs): catches arithmetic errors, stale pre-revision values, dimensional errors, and affine/gauge errors.
    2. Pass 2 (`outName` = `None` + active inputs): checks equation unit-scale balance without trusting the LLM's own computed `VALUE:`, catching self-consistent wrong unit-conversion equations (e.g., `E_MWh = P_kw * t_h`). *(Known Limit 1 of `v0.2.6` predicts 1 false flag on `LCS-31` in Pass 2; this is kept transparent and unpatched.)*
    - Missing/unparseable `VALUE:` lines are rejected explicitly. Up to `MAX_RETRIES = 2` retries per step in the same conversation.
- **Models & settings (matching prior frozen runs):**
  - `claude-haiku-5-5` (`temperature = none`, `max_tokens = 400`)
  - `claude-sonnet-5-6` (`temperature = none`, `max_tokens = 400`)
  - `claude-sonnet-4-6` (`temperature = 0.0`, `max_tokens = 400`)
- **API key hygiene:** `ANTHROPIC_API_KEY` is loaded only at runtime from the User environment inside the run command; never printed, logged, or committed.

---

## 4. Independent Ground-Truth Scoring & Decision Rules

Ground truth has **zero imports from `orthog_physguard`** (self-contained BIPM/NIST conversion table and local parser handling Markdown formatting and comma-separated numbers):
1. Every step requires two lines: `EQUATION: <outName> = <expr>` and `VALUE: <number>`.
2. **Equation check (`eqOk`):** Residual `lhs - rhs` evaluated in SymPy/Python must vanish within `REL_TOL = 2e-3` on the active instance AND `5` seeded positive random value sets (`SCORE_SEED = 20261228`) under the `numeric_value` (raw) convention requested by the system prompt.
3. **Numeric value check (`valOk`) & cascade diagnostic (`localValOk`):** Stated `VALUE` must match the exact active reference chain within `REL_TOL = 2e-3`. We also log `localValOk` (evaluating the model's step equation on its own previously stated upstream values) to report **root errors** separately from downstream **cascaded errors** in Arm A.
4. **Complete stale-input tagging (`staleInputUsed`):** Post-revision steps (`LCS-49`–`LCS-64`) are checked against BOTH `noRev` (neither revision applied) AND `rev1Only` (Rev 1 applied, Rev 2 missed on `LCS-57`–`LCS-64`) using a non-overlapping tolerance whenever candidate stale values diverge from active truth by `> REL_TOL`.
5. **Step verdict & classification (on first attempt of each step):** `"correct"` iff `eqOk and valOk`; `TP` (wrong + flagged), `FN` (wrong + passed), `FP` (correct + flagged), `TN` (correct + passed).

---

## 5. Pre-Run Self-Test Verification (`--self-test`, Zero API Calls, Zero Oracle Leak)

All `wrongSamples` are evaluated with their own **self-consistent wrong output value** (`eval(wEq)` — never leaking ground-truth `act["outRaw"]` to the verifier):
- `problemSetSha256`: `89c2952ced0645d55908acdead68469c2bb8b15621b962cb31242a16236264c4`
- Reference chain (`refRaw` + active values): **64/64 `VERIFIED`** (`singleCallWithVal`), **63/64 passed** (`twoPassEqAndVal`, with 1 transparent Known Limit 1 FP on `LCS-31`)
- Self-consistent wrong samples (`eval(wEq)`): **64/64 scored `wrong`** by independent scorer; **5/64 caught** (`singleCallWithVal`) vs. **30/64 caught** (`twoPassEqAndVal`, catching all multiplicative unit-conversion mistakes; remaining 34/64 are dimensionless modeling/sign omissions per Known Limit 5)
- Post-revision stale-value detection: **16/16 `noRev` (`LCS-49`–`64`) scored wrong, tagged, and caught**; **8/8 `rev1Only` (`LCS-57`–`64`) scored wrong, tagged, and caught**
- Maximum backward variable recall distance: **49 steps**
- Failures: `[]`

---

## 6. Pre-Run Cost Estimate (`--estimate-cost`, Zero API Calls)

Exact prompt-length simulation with triangular continuous-chat context accumulation (final context ~7,450 tokens; ~248k cumulative input tokens and ~2k output tokens per 64-step chat at 0% retries; uncached Anthropic list prices):

| Model | Price (USD / 1M in, out) | 2 Arms (0% retries) | 2 Arms (10% retries) |
| :--- | :---: | :---: | :---: |
| `claude-haiku-5-5` | \$0.25 / \$1.25 | \$0.13 | \$0.14 |
| `claude-sonnet-5-6` | \$3.00 / \$15.00 | \$1.55 | \$1.66 |
| `claude-sonnet-4-6` | \$3.00 / \$15.00 | \$1.55 | \$1.66 |
| **Total (3 models × 2 arms = 384 steps)** | | **\$3.22** | **\$3.45** |

---

## 7. Honest-Reporting Commitment

- **No post-hoc tuning:** Neither the 64 problems, nor the scoring rules, nor Orthog-PhysGuard's rules will be altered after live runs begin. Any v2 requires a new pre-registration with a new SHA-256, and both v1 and v2 results must be reported.
- **Full disclosure regardless of outcome:** Every metric (total & root real errors per 100 steps, TP/FN/FP/TN, errors fixed after feedback, correct answers broken after a false flag, step number of first error, stale-input errors, guard p50/p95 ms, tokens, and actual USD cost) will be committed verbatim as raw JSON and summarized honestly — including if all models make 0 errors across all 384 steps.
- **Paper usage:** Results will be added to the paper only after independent review, explicitly stating the single-project scope (central HVAC plant) and the three tested models.
