# Standard Repository Physics Test Class (`OrthogPhysGuardTestCase`)

Make deterministic physics, SI unit-scale, same-unit component-role, and governing-law gating a **standard automated unit test class** across every engineering repository (Python, MATLAB, LaTeX, or Markdown).

---

## 1. Python Repositories (`unittest` or `pytest` — 6 Lines)

Install the zero-dependency engine once in your Python environment:

```bash
pip install -e /path/to/orthogAndphysGuardLLM   # or pinned tag @v0.2.4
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
    CHECK_MCP_CONTRACT = True                # verifies all 7 MCP plugin tools
```

Running `python -m unittest discover -s tests` or `pytest` automatically verifies:
1. **Ruleset Integrity & Core Invariant:** Validates versioned `RULESET_VERSION` + 64-hex `ruleset_sha256` and runs the dimensional-before-numerical self-check.
2. **Inline Repository Equations:** Scans `.py`, `.m`, `.c/.cpp`, `.tex`, `.md`, and `.physguard.json` files for inline `physguard:` annotations and fails with exact `file:line` diagnostics on any blocking error.
3. **MCP Plugin Contract:** Verifies all 7 JSON-RPC 2.0 MCP tools respond cleanly with Gemini/Claude/Codex-compatible schemas.

You can also assert individual equations inside domain unit tests with `assert_physics_verified(...)`:

```python
from orthog_physguard.testing import assert_physics_verified

assert_physics_verified(
    "Q_dot = h_conv * A_area * (T1 - T2)",
    {"Q_dot": {"unit": "W", "value": 5000}, "h_conv": {"unit": "W/(m^2*K)", "value": 50},
     "A_area": {"unit": "m^2", "value": 2}, "T1": {"unit": "K", "value": 350}, "T2": {"unit": "K", "value": 300}},
    domain="thermo_hvac",
    governing_law="newton_cooling",
)
```

---

## 2. MATLAB Repositories (`matlab.unittest.TestCase`)

Copy [`templates/testOrthogPhysGuardGate.m`](../templates/testOrthogPhysGuardGate.m) into your MATLAB repository's `tests/` directory, customize `TargetPaths`, and annotate critical physical equations with `% physguard: ...` comments:

```matlab
% physguard: domain=thermo_hvac law=newton_cooling vars={Q_dot:W, h_conv:W/(m^2*K), A_area:m^2, T1:K, T2:K}
Q_dot = h_conv * A_area * (T1 - T2);
```

Then run `runtests('tests/testOrthogPhysGuardGate.m')` as part of your standard MATLAB suite.
