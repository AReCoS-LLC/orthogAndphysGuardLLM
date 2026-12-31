# Using Orthog-PhysGuard in an AI-assisted engineering workflow

This page explains where the verifier belongs when an AI assistant writes engineering calculations. It shows how to put it there with `CalcSession`, and gives a two-week pilot protocol for measuring whether it catches real errors.

## Where to place the check

| Order | Placement | When it runs | What it can confirm | Tool |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Calculation step** | Every time an equation is evaluated on real inputs | Units, conversion factors, dimensions and the numbers themselves, for each step | `CalcSession` (this page) |
| 2 | Commit or CI gate | When calculation code, LaTeX or Markdown changes | Units, conversion factors and dimensions of annotated equations | `orthog-physguard gate`, pre-commit hook, GitHub Action |
| 3 | Documentation certificate | When a calculation report is issued | A signed record of what was checked | `writeBundle`, `verify-cert` |

The calculation step comes first because the verifier is strongest when every quantity has a value and a unit. Without values it can only check structure. With values, Stage 3 checks the equation numerically, so wrong conversion factors, °F/K slips and an implementation that differs from its declared equation are all caught. At generation time, the moment an AI first drafts an equation, the verifier is useful as an optional MCP tool, but it should not block. A draft is not yet a calculation.

## The calculation-step API

```python
from orthog_physguard import CalcSession, PhysGuardRejection

calc = CalcSession("AHU-3 chilled-water sizing", domain="thermo_hvac")   # unitConvention="numeric_value"

qSens = vAir * 0.00047194744320000004 * rhoAir * cpAir * (tReturn - tSupply) * 5 / 9
calc.check(
    "sensible coil load",
    "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
    inputs={"V_air": (vAir, "cfm"), "rho_air": (rhoAir, "kg/m^3"), "cp_air": (cpAir, "J/(kg*K)"),
            "T_return": (tReturn, "degF"), "T_supply": (tSupply, "degF")},
    output=("Q_sens", qSens, "W"),
)

@calc.equation("P_pump = V_chw * 6.30901964e-05 * dp_pump * 6894.757293168 / (eta_pump * eta_motor) / 1000",
               units={"V_chw": "gpm", "dp_pump": "psi", "eta_pump": "1", "eta_motor": "1"},
               output=("P_pump", "kW"))
def pumpPower(V_chw, dp_pump, eta_pump, eta_motor):
    ...

calc.writeBundle("calcRecord/")
```

Each step is checked in two passes:

1. **Structure pass, units only.** The declared equation is checked from its units alone. This pass ignores the computed result on purpose. That result comes from the same code, so a check based on values alone would only confirm that the code agrees with its own equation, right or wrong. It catches a wrong or missing conversion factor even when the code matches its equation.
2. **Value pass, actual inputs and computed result.** The same equation is checked with the real numbers. This catches code that drifts from its declared equation, and applies the domain rules to the actual values.

| Outcome | Status | What happens |
| :--- | :--- | :--- |
| `verified` | `VERIFIED` | The result is used. |
| `needsReview` | `DIMENSIONALLY_CONSISTENT_UNVERIFIED` | The result is used and flagged; `unverifiedAspects` says what could not be confirmed. |
| `rejected` | Any other status, or a failed structure pass | `PhysGuardRejection` is raised before the result is used. With `onReject="record"` it is logged instead. |

`writeBundle` writes:
- `calcLog.json`: every step with its inputs, output, status, errors and ruleset hash;
- `calcReport.md`: a one-table summary for the calculation report;
- one HTML certificate per step, which `orthog-physguard verify-cert` can check;
- `manifest.sha256.json`, covering every file.

## Worked example

`python examples/hvacSizingWithRuntimeCheck.py` sizes an air-handler coil, the chilled-water flow, the pump power and the motor current in the units the project uses: cfm, °F, gpm, psi, kW and V.

| Run | Defect | Result |
| :--- | :--- | :--- |
| A | none | 4/4 steps verified, certificate bundle written |
| B | °F temperature rise used as kelvin (`5/9` missing) in both the code and its equation | blocked at step 2 by the structure pass; steps 3 and 4 never run on the wrong flow |
| C | `/1000` for kW forgotten in the code only | blocked at step 3 by the value pass |

## What it cannot do

- It checks the equation that was declared. If the declared equation uses the wrong physics but has consistent units and correct conversions, for example the wrong governing law, it passes unless a `governingLaw` is given.
- Stage 5 `governingLaw` checks exact symbolic equivalence in unit-free / coherent-SI form (without raw unit-conversion literals). When checking a step against a `governingLaw`, write the step in coherent SI or pass `unitConvention="quantity"` for that step (as in Step 4 of `examples/hvacSizingWithRuntimeCheck.py`, where Pass 2 still checks exact SI numeric agreement against the code-computed result).
- Under `unitConvention="numeric_value"`, Pass 1 checks units without values:
  - A literal that combines a conversion and a physical prefactor (`577.35` = 1000/√3) cannot be split and is rejected; write the factors separately (`1000 / sqrt(3)`) so Pass 1 can attribute the physical prefactor (reported as `needsReview` until confirmed by a `governingLaw` or engineer review).
  - All absolute affine temperature conversions (`T_K = T_C + 273.15`, `T_K = (T_F - 32) * 5 / 9 + 273.15`) are unconditionally rejected by Pass 1 under `numeric_value` because the additive offset is not a multiplicative literal; temperature *differences* such as `(T_return - T_supply) * 5 / 9` pass. See `docs/verifierUnitConventions.md`.
- In the 2026-12-27 live tests, three Claude models made no equation errors on 120 problems. The check's value in practice therefore has to be measured on real work. That is what the pilot below is for.

## Two-week pilot protocol

**Goal:** measure, on real calculations, how often the check catches an error the engineer would have missed, and how often it raises a false alarm.

**Scope:** one engineer and one project type, such as HVAC load and equipment sizing. The calculations are written or edited with an AI assistant and run through `CalcSession`. Nothing changes in how the work is done except the instrumentation.

**Setup, day 0:**
1. Pin the verifier version and ruleset hash, which are in every `calcLog.json`.
2. Instrument each calculation script with `calc.check` or `@calc.equation`, using `onReject="record"` so the work is never blocked during the pilot.
3. Write each run's bundle to a dated folder.

**Log every flagged step (`rejected` or `needsReview`)** in a table:

| Field | Values |
| :--- | :--- |
| date, project code, step | free text; projects by code only |
| outcome | `rejected` / `needsReview` |
| engineer's verdict | `trueError` / `falseAlarm` / `unclear` |
| would the engineer have caught it without the check? | `yes` / `no` / `unsure` |
| error class | conversion factor / temperature scale / gauge vs absolute / code drift / wrong physics / other |
| minutes spent on the flag | number |

Also count the steps checked and the steps that passed. A sample of passed steps is reviewed by hand at the end of each week (about 10 per week) to estimate missed errors.

**Results reported after two weeks:**
- steps checked;
- true catches, and how many of them would have been missed;
- false alarms per 100 steps;
- missed errors found in the hand-reviewed sample;
- engineer minutes spent on flags.

Say plainly if no real error was caught. That is a valid result and is reported as such.

**Decision rule (set before the pilot starts):**
- **Keep the check as a blocking gate** if false alarms stay below 2 per 100 steps and at least one true catch would otherwise have been missed.
- **Keep it non-blocking** if there are no true catches but few false alarms: it then serves as a record.
- **Fix the verifier before going further** if false alarms are higher.

**Data handling:** pilot logs contain project codes and equations only. Customer data stays out of the logs, issues and commits.
