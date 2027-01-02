# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Standard Repository Physics Gate Test Class + Milestone 1-4 Production Contract Tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orthog_physguard import (
    MAX_AST_DEPTH,
    MAX_BATCH_ITEMS,
    MAX_EQUATION_CHARS,
    MAX_REQUEST_BYTES,
    OrthogonalStructureStore,
    RULESET_VERSION,
    assert_physics_verified,
    dispatch_api_request,
    get_ruleset_manifest,
    verify_batch,
    verify_certificate_html,
    verify_engineering_answer,
)
import orthog_physguard.testing as opg_testing


class TestOrthogPhysGuardStandardRepoGate(opg_testing.OrthogPhysGuardTestCase):
    """Dogfoods the standard drop-in OrthogPhysGuardTestCase on this repository."""

    REPO_ROOT = ROOT
    TARGET_PATHS = ("examples",)
    STRICT = False
    ALLOW_ZERO_ANNOTATIONS = True
    CHECK_MCP_CONTRACT = True


class TestProductionContractsAndMilestones(unittest.TestCase):
    """Tests for Milestone 1-4 production contracts: versioned rules, bounds, incomplete context & tools."""

    def test_versioned_ruleset_manifest_and_api_routes(self) -> None:
        manifest = get_ruleset_manifest()
        self.assertEqual(manifest["ruleset_version"], RULESET_VERSION)
        self.assertEqual(len(manifest["ruleset_sha256"]), 64)
        self.assertEqual(manifest["domains_count"], 4)
        self.assertGreaterEqual(manifest["governing_laws_count"], 72)

        code_h, _, body_h = dispatch_api_request("GET", "/health")
        self.assertEqual(code_h, 200)
        health = json.loads(body_h.decode("utf-8"))
        self.assertEqual(health["ruleset_version"], RULESET_VERSION)
        self.assertEqual(health["ruleset_sha256"], manifest["ruleset_sha256"])
        self.assertEqual(health["limits"]["max_request_bytes"], MAX_REQUEST_BYTES)

        code_r, _, body_r = dispatch_api_request("GET", "/v1/rules")
        self.assertEqual(code_r, 200)
        rules_resp = json.loads(body_r.decode("utf-8"))
        self.assertEqual(rules_resp["ruleset_sha256"], manifest["ruleset_sha256"])

    def test_bounded_execution_guards(self) -> None:
        base_vars = {
            "Q_dot": {"unit": "W", "value": 5000.0},
            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
            "A_area": {"unit": "m^2", "value": 2.0},
            "T1": {"unit": "K", "value": 350.0},
            "T2": {"unit": "K", "value": 300.0},
        }
        # 1. Oversized equation length > MAX_EQUATION_CHARS
        long_eq = "Q_dot = " + " + ".join(["h_conv * A_area * (T1 - T2)"] * 220)
        self.assertGreater(len(long_eq), MAX_EQUATION_CHARS)
        r_long = verify_engineering_answer(long_eq, base_vars, domain="thermo_hvac")
        self.assertEqual(r_long.status, "UNSUPPORTED_EXPRESSION")

        # 2. Deep parenthesis nesting > MAX_AST_DEPTH
        deep_eq = "Q_dot = " + ("(" * (MAX_AST_DEPTH + 10)) + "h_conv * A_area * (T1 - T2)" + (")" * (MAX_AST_DEPTH + 10))
        r_deep = verify_engineering_answer(deep_eq, base_vars, domain="thermo_hvac")
        self.assertEqual(r_deep.status, "UNSUPPORTED_EXPRESSION")

        # 3. Oversized HTTP payload -> 413 Payload Too Large
        code_413, _, _ = dispatch_api_request("POST", "/v1/verify", b"A" * (MAX_REQUEST_BYTES + 1))
        self.assertEqual(code_413, 413)

        # 4. Oversized batch -> ValueError / HTTP 413
        item = {"equation": "Q_dot = h_conv * A_area * (T1 - T2)", "variables": base_vars}
        with self.assertRaises(ValueError):
            verify_batch([item] * (MAX_BATCH_ITEMS + 1))

    def test_incomplete_context_explicit_diagnostics(self) -> None:
        # Missing numeric values -> explicitly reported in missing_context
        r_nonum = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
            domain="thermo_hvac",
        )
        self.assertEqual(r_nonum.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertTrue(any("Incomplete numeric context" in m for m in r_nonum.missing_context))

        # Bound Cl(N,0) variables without explicit role_slot_constraints -> flagged in missing_context
        store = OrthogonalStructureStore()
        store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
        store.bind("beam", "length", "L_beam", "m", 2.0)
        store.build_superposition()
        r_noslots = verify_engineering_answer(
            "M_wall = F_tip * L_beam",
            {"M_wall": {"unit": "N*m", "value": 8000.0}, "F_tip": {"unit": "N", "value": 4000.0}, "L_beam": {"unit": "m", "value": 2.0}},
            domain="mechanics_structures",
            assumptions={"orthogonal_store": store},
        )
        self.assertTrue(any("Incomplete role-slot context" in m for m in r_noslots.missing_context))

        # Gauge pressure without explicit EquipmentContext -> default sea-level p_atm flagged
        r_gauge = verify_engineering_answer(
            "dP = P_dis - P_suc",
            {"dP": {"unit": "Pa", "value": 500000.0}, "P_dis": {"unit": "barg", "value": 15.0}, "P_suc": {"unit": "barg", "value": 10.0}},
            domain="fluid_systems",
        )
        self.assertTrue(any("Implicit ambient pressure reference" in m for m in r_gauge.missing_context))

    def test_rest_api_certificate_and_role_swap_parity(self) -> None:
        payload = {
            "domain": "mechanics_structures",
            "equation": "M_wall = F_tip * L_beam",
            "variables": {
                "M_wall": {"unit": "N*m", "value": 8000.0},
                "F_tip": {"unit": "N", "value": 4000.0},
                "L_beam": {"unit": "m", "value": 2.0},
            },
            "role_bindings": [
                {"component": "beam_tip", "role": "force", "symbol": "F_tip", "unit": "N", "value_si": 4000.0},
                {"component": "beam", "role": "length", "symbol": "L_beam", "unit": "m", "value_si": 2.0},
            ],
            "role_slot_constraints": [
                {"component": "beam_tip", "role": "force", "position": "paired_with", "partner_role": ["beam", "length"]},
            ],
            "format": "certificate",
        }
        code, ctype, data = dispatch_api_request("POST", "/v1/verify", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        cchk = verify_certificate_html(data.decode("utf-8"))
        self.assertTrue(cchk.authentic, cchk.errors)

        # Helper assertion smoke test (including unit_convention forwarding)
        rep = assert_physics_verified(
            "P = V * I",
            {"P": {"unit": "W", "value": 24.0}, "V": {"unit": "V", "value": 12.0}, "I": {"unit": "A", "value": 2.0}},
            domain="electrical_circuits",
        )
        self.assertEqual(rep.status, "VERIFIED")

        rep_qty = assert_physics_verified(
            "V_v = I_ma * R_ohm",
            {"V_v": {"unit": "V", "value": 6.0}, "I_ma": {"unit": "mA", "value": 20.0}, "R_ohm": {"unit": "Ohm", "value": 300.0}},
            domain="electrical_circuits",
            unit_convention="quantity",
        )
        self.assertEqual(rep_qty.status, "VERIFIED")

    def test_matlab_gate_template_is_neutral_and_well_formed(self) -> None:
        tpl = (ROOT / "templates" / "testOrthogPhysGuardGate.m").read_text(encoding="utf-8")
        self.assertIn("classdef testOrthogPhysGuardGate < matlab.unittest.TestCase", tpl)
        self.assertIn("TargetPaths", tpl)
        self.assertIn("StrictMode", tpl)
        self.assertIn("PythonExe", tpl)
        self.assertIn("-m orthog_physguard gate", tpl)
        # Neutral template must remain decoupled from repository-specific branding
        self.assertNotIn("arecos", tpl.lower())
        # Consecutive properties assignments must have vertically aligned '='
        prop_lines = [ln for ln in tpl.splitlines() if any(k in ln for k in ("TargetPaths", "StrictMode", "PythonExe")) and "=" in ln]
        eq_cols = {ln.index("=") for ln in prop_lines}
        self.assertEqual(len(eq_cols), 1, f"Misaligned '=' columns in template properties: {prop_lines}")

    def test_milestone1_pre_approval_and_milestone2_cohort_validator(self) -> None:
        from examples.pre_approval_workflow import main as pre_approval_main
        self.assertEqual(pre_approval_main(), 0)

        from evaluation_kit.blind_external_protocol.cohort_validator import (
            run_competing_tool_comparison,
            validate_blind_cohort,
        )
        pack = ROOT / "evaluation_kit" / "blind_external_protocol" / "submission_template.json"
        val = validate_blind_cohort(pack, target_min_problems=1000)
        self.assertTrue(val["schema_valid"], val["errors"])
        self.assertEqual(val["n_problems"], 6)
        self.assertFalse(val["meets_milestone2_scale_target"])

        comp = run_competing_tool_comparison(pack)
        self.assertEqual(comp["tools"]["orthog_physguard_complete"]["caught_initial_defects"], 4)
        self.assertEqual(comp["tools"]["dict_ast_identical_rules"]["caught_initial_defects"], 4)

    def test_milestone3_multi_model_report_comparison(self) -> None:
        from benchmarks.blind_external_eval_harness import compare_multi_model_reports, run_protocol_self_test
        res = run_protocol_self_test()
        self.assertIn("milestone3_commercial_targets", res)
        self.assertTrue(res["milestone3_commercial_targets"]["meets_error_reduction_target"])
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "model_a.json"
            p1.write_text(json.dumps(res), encoding="utf-8")
            agg = compare_multi_model_reports([p1])
            self.assertEqual(agg["models_compared"], 1)
            self.assertIn("Multi-LLM Blind External Evaluation Scorecard", agg["markdown"])


if __name__ == "__main__":
    unittest.main()
