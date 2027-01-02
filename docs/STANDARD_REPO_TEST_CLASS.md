# Standard Repository Physics Test Class (`OrthogPhysGuardTestCase`)

Make deterministic physics, SI unit-scale, same-unit component-role, and governing-law gating a **standard automated unit test class** across every engineering repository (Python, MATLAB, LaTeX, or Markdown).

---

## 1. Python Repositories (`unittest` or `pytest` — 6 Lines)

Install the zero-dependency engine once in your Python environment:

```bash
pip install -e /path/to/orthogAndphysGuardLLM   # or pinned tag @v0.2.6
```

Then add `tests/test_physguard_repo_gate.py` to any repository:

```python
from pathlib import Path
from orthog_physguard.testing import OrthogPhysGuardTestCase


class TestRepositoryPhysicsGate(OrthogPhysGuardTestCase):
    REPO_ROOT = Path(__file__).resolve().parent.parent
    TARGET_PATHS = ("src", "docs", "paper")  # adjust to repo layout
    STRICT = False                           # set True to fail on UNVERIFIED
    ALLOW_ZERO_ANNOTATIONS = True            # set False once inline tags exist
    CHECK_MCP_CONTRACT = True                # verifies all 10 MCP plugin tools
```

Running `python -m unittest discover -s tests` or `pytest` automatically verifies:
1. **Ruleset Integrity & Core Invariant:** Validates versioned `RULESET_VERSION` + 64-hex `ruleset_sha256`, confirms all 4 domain packages and >= 72 curated governing laws are registered, and runs the dimensional-before-numerical self-check.
2. **Inline Repository Equations:** Scans `.py`, `.m`, `.c/.cpp`, `.tex`, `.md`, and `.physguard.json` files for inline `physguard:` annotations and fails with exact `file:line` diagnostics on any blocking error.
3. **MCP Plugin Contract:** Verifies all 10 JSON-RPC 2.0 MCP tools respond cleanly with Gemini/Claude/Codex-compatible schemas.

You can also assert individual equations (including Stage 5 governing laws, ISO 80000-1 `unit_convention`, and Clifford `Cl(N,0)` `role_slot_constraints`) inside domain unit tests with `assert_physics_verified(...)`:

```python
from orthog_physguard import OrthogonalStructureStore, RoleSlotConstraint
from orthog_physguard.testing import assert_physics_verified

store = OrthogonalStructureStore()
store.bind("coil_air", "effective_mass_flow", "m_dot_air_eff", "kg/s", 0.42)
store.bind("coil_air", "nominal_mass_flow", "m_dot_air_nom", "kg/s", 0.60)
store.bind("air", "specific_heat", "c_p_air", "J/(kg*K)", 1006.0)
store.bind("supply_air", "temperature", "T_sup", "K", 308.15)
store.bind("room_air", "temperature", "T_room", "K", 294.15)
store.build_superposition()

assert_physics_verified(
    "Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)",
    {
        "Q_sup": {"unit": "W", "value": 0.42 * 1006.0 * 14.0},
        "m_dot_air_eff": {"unit": "kg/s", "value": 0.42},
        "c_p_air": {"unit": "J/(kg*K)", "value": 1006.0},
        "T_sup": {"unit": "K", "value": 308.15},
        "T_room": {"unit": "K", "value": 294.15},
    },
    domain="thermo_hvac",
    governing_law="coil_room_sensible_balance",
    assumptions={"orthogonal_store": store},
    role_slot_constraints=[
        RoleSlotConstraint("coil_air", "effective_mass_flow", position="paired_with", partner_role=("air", "specific_heat")),
        RoleSlotConstraint("supply_air", "temperature", position="positive_term"),
        RoleSlotConstraint("room_air", "temperature", position="negative_term"),
    ],
)
```

For runtime step-by-step calculation checking with automatic SHA-256 certificate bundles, see [`CalcSession`](../examples/hvacSizingWithRuntimeCheck.py) (which also supports `governingLaw` and `roleSlotConstraints` on each step).

---

## 2. MATLAB Repositories (`matlab.unittest.TestCase`)

Copy [`templates/testOrthogPhysGuardGate.m`](../templates/testOrthogPhysGuardGate.m) into your MATLAB repository's `tests/` directory, customize `TargetPaths` (and `PythonExe` if using a virtualenv), and annotate critical physical equations with `% physguard: ...` comments:

```matlab
% physguard: domain=thermo_hvac law=zeotropic_dew_superheat vars={DeltaT_sh:K, T_suc:K, T_dew:K}
DeltaT_sh = T_suc - T_dew;
```

Then run `runtests('tests/testOrthogPhysGuardGate.m')` as part of your standard MATLAB suite. The template maintains strict vertical `=` alignment and contains no repository-specific branding, so it can be dropped directly into any MATLAB repository.
