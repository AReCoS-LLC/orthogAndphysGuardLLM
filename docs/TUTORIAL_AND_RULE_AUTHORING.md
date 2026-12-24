# Tutorial & Custom Rule-Authoring Guide

This guide covers:
1. Running post-generation verification & closed-loop correction with a hosted or local LLM
2. Using generation-time BPE prefix-trie and PyTorch `SO(K)` constraints
3. Authoring and registering your own custom engineering `DomainPackage`

---

## 1. Quickstart: Verify a Single LLM-Generated Equation

```python
from orthog_physguard import VariableSpec, verify_engineering_answer

variables = {
    "Q_dot": VariableSpec("W", value=5000.0, description="Convective heat transfer rate"),
    "h_conv": VariableSpec("W/(m^2*K)", value=50.0, description="Heat transfer coefficient"),
    "A_area": VariableSpec("m^2", value=2.0, description="Surface area"),
    "T1": VariableSpec("K", value=350.0, description="Wall temperature"),
    "T2": VariableSpec("K", value=300.0, description="Fluid temperature"),
}

# Catch missing surface area A_area
bad = verify_engineering_answer("Q_dot = h_conv*(T1 - T2)", variables)
print(bad.status)                 # "ERROR_DETECTED"
print(bad.checks["dimensions"])   # StageCheckResult(status='failed', ...)
print(bad.llm_feedback)           # Ready to send directly to your LLM

# Recheck revised equation
good = verify_engineering_answer("Q_dot = h_conv*A_area*(T1 - T2)", variables)
print(good.status)                # "VERIFIED"
print(good.to_markdown())         # Reviewable engineering audit report
```

### CLI Usage

```bash
python -m orthog_physguard verify \
  --equation "Q_dot = h_conv*A_area*(T1 - T2)" \
  --vars '{"Q_dot":{"unit":"W","value":5000},"h_conv":{"unit":"W/(m^2*K)","value":50},"A_area":{"unit":"m^2","value":2},"T1":{"unit":"K","value":350},"T2":{"unit":"K","value":300}}'
```

---

## 2. Connecting to a Hosted LLM (Generate -> Check -> Revise -> Recheck)

```python
from orthog_physguard import (
    EngineeringVerificationLoop,
    make_openai_compatible_adapter,
)

# Works with OpenAI, Azure OpenAI, vLLM, Ollama, or any OpenAI-compatible endpoint:
llm_fn = make_openai_compatible_adapter(model="gpt-4o-mini")  # reads OPENAI_API_KEY

loop = EngineeringVerificationLoop(
    llm_fn,
    domain="thermo_hvac",
    max_retries=3,
    timeout_s=30.0,
)
result = loop.run(
    "Write the steady-state convective heat transfer rate Q_dot.",
    variables={
        "Q_dot": "W",
        "h_conv": "W/(m^2*K)",
        "A_area": "m^2",
        "T1": "K",
        "T2": "K",
    },
)
print(result.final_status)        # "VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED", or "UNRESOLVED"
print(result.final_equation)
if result.final_status == "UNRESOLVED":
    print(result.unresolved_reason)
```

---

## 3. Refrigerant Property Verification (Optional CoolProp)

Install CoolProp (`pip install ".[coolprop]"`) and attach `EquipmentContext` + `StatePointSpec`:

```python
from orthog_physguard import (
    EngineeringContext,
    EquipmentContext,
    StatePointSpec,
    verify_engineering_answer,
)

ctx = EngineeringContext(
    equipment=EquipmentContext(equipment_type="compressor", refrigerant="R410A"),
    state_points={
        "suction": StatePointSpec("suction", "R410A", P=900e3, T=285.0, reported_h=429700.0),
    },
)
ctx.register_variable("W_comp", "W", value=2160.0)
ctx.register_variable("m_dot", "kg/s", value=0.05)
ctx.register_variable("h_suc", "J/kg", value=429700.0)
ctx.register_variable("h_dis", "J/kg", value=472900.0)
ctx.register_variable("P_suc", "Pa", value=900e3)
ctx.register_variable("T_suc", "K", value=285.0)
ctx.register_variable("P_dis", "Pa", value=2600e3)
ctx.register_variable("eta_is", "1", value=0.75)

report = verify_engineering_answer("W_comp = m_dot * (h_dis - h_suc)", context=ctx)
print(report.to_markdown())
```

---

## 4. Authoring a Custom Engineering Domain Package

Subclass `DomainPackage`, implement `check(...)`, and register it with `register_domain_package(...)`:

```python
from orthog_physguard import (
    DomainCheckResult,
    DomainPackage,
    register_domain_package,
    verify_engineering_answer,
)

class PumpHydraulicsDomain(DomainPackage):
    name = "pump_hydraulics"
    description = "Centrifugal pump head, NPSH, and hydraulic power checks."
    default_assumptions = {"incompressible": True, "check_cavitation": True}
    available_rules = ("cavitation_npsh", "pump_efficiency")

    def check(self, equation, analysis, variables, assumptions=None, rules=None, **kwargs):
        res = DomainCheckResult(
            active_assumptions={**self.default_assumptions, **(assumptions or {})},
            rules_applied=list(self.available_rules),
        )
        npsh_a = variables["NPSH_a"].value_si() if "NPSH_a" in variables else None
        npsh_r = variables["NPSH_r"].value_si() if "NPSH_r" in variables else None
        if npsh_a is not None and npsh_r is not None:
            if npsh_a <= npsh_r:
                res.detected_errors.append(
                    f"Cavitation violation: NPSH_a ({npsh_a:g} m) <= NPSH_r ({npsh_r:g} m)."
                )
            else:
                res.satisfied_constraints.append(
                    f"Cavitation margin satisfied (NPSH_a = {npsh_a:g} m > NPSH_r = {npsh_r:g} m)."
                )
        return res

register_domain_package(PumpHydraulicsDomain())

rep = verify_engineering_answer(
    "P_hyd = rho * g * Q_vol * H_pump",
    {
        "P_hyd": {"unit": "W", "value": 9810.0},
        "rho": {"unit": "kg/m^3", "value": 1000.0},
        "g": {"unit": "m/s^2", "value": 9.81},
        "Q_vol": {"unit": "m^3/s", "value": 0.05},
        "H_pump": {"unit": "m", "value": 20.0},
        "NPSH_a": {"unit": "m", "value": 2.0},
        "NPSH_r": {"unit": "m", "value": 3.5},
    },
    domain="pump_hydraulics",
)
print(rep.status)           # "ERROR_DETECTED"
print(rep.detected_errors)  # ["Cavitation violation: NPSH_a (2 m) <= NPSH_r (3.5 m)."]
```

### Best Practices for Authoring Rules
1. **First-principles only (zero ad-hoc patches):** Base every error on exact dimensional, thermodynamic, conservation, or operating-limit criteria.
2. **Be explicit about `unverified_aspects`:** Whenever a rule cannot run because a numeric operating point or assumption is missing, record it in `unverified_aspects` rather than silently passing.
3. **Never guess undefined symbols:** Rely on `analyze_expression` to enforce explicit unit definitions.
