# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for the 3 additional domain packages (mechanics_structures,
electrical_circuits, fluid_systems), OrthogonalStructureStore Cl(N,0) role
binding & same-unit swap detection, and the dimensional-before-numerical
invariant across all 4 domains.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    CustomRule,
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    __version__,
    dispatch_api_request,
    verify_batch,
    verify_engineering_answer,
)


class TestOrthogonalStructureStore(unittest.TestCase):
    def test_exact_two_stage_recovery_and_same_unit_swap_detection(self) -> None:
        store = OrthogonalStructureStore(payload_dim=8, seed=42)
        store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
        store.bind("flange_bolt", "force", "F_bolt", "N", 12000.0)
        store.bind("beam_root", "moment", "M_wall", "N*m", 8000.0)
        store.bind("beam", "length", "L_beam", "m", 2.0)
        store.build_superposition()

        # Exact machine-precision recovery across all bound entries
        for rec in store.query_all():
            self.assertTrue(rec.exact_symbol_match)
            self.assertLess(rec.l2_error, 1e-12)
            self.assertLess(rec.max_crosstalk_interference, 1e-12)
            self.assertGreater(rec.cosine_similarity, 1.0 - 1e-12)

        # Matched-payload interference comparison shows nonzero HRR/MAP interference vs 0.0 Cl(N,0)
        cmp = store.compare_matched_payload_interference(seed=7)
        self.assertLess(cmp["clifford_cl_n0"]["max_l2_error"], 1e-12)
        self.assertGreater(cmp["hrr_matched_payload"]["mean_l2_error"], 0.1)
        self.assertGreater(cmp["map_vsa_matched_payload"]["mean_l2_error"], 0.1)

        # Correct role binding passes
        ok_good, errs_good = store.verify_equation_roles(
            ["M_wall", "F_tip", "L_beam"],
            [("beam_root", "moment"), ("beam_tip", "force"), ("beam", "length")],
        )
        self.assertTrue(ok_good, errs_good)

        # Swapped same-unit variable F_bolt [N] for F_tip [N] is caught!
        ok_swap, errs_swap = store.verify_equation_roles(
            ["M_wall", "F_bolt", "L_beam"],
            [("beam_root", "moment"), ("beam_tip", "force"), ("beam", "length")],
        )
        self.assertFalse(ok_swap)
        self.assertTrue(any("same-unit swap" in e.lower() for e in errs_swap))

    def test_ast_expression_tree_role_verification_when_both_vars_present(self) -> None:
        # Both F_tip [N] and F_bolt [N] appear in the SAME equation — set membership misses it,
        # but AST term-pairing catches F_bolt paired with L_beam instead of F_tip * L_beam!
        store = OrthogonalStructureStore(payload_dim=8, seed=99)
        store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
        store.bind("flange_bolt", "force", "F_bolt", "N", 12000.0)
        store.bind("beam", "length", "L_beam", "m", 2.0)
        store.bind("flange", "lever", "d_bolt", "m", 0.1)
        store.bind("beam_root", "moment", "M_tot", "N*m", 9200.0)
        store.build_superposition()

        slots = [
            RoleSlotConstraint("beam_root", "moment", position="lhs"),
            RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")),
            RoleSlotConstraint("flange_bolt", "force", position="paired_with", partner_role=("flange", "lever")),
        ]
        # Correct pairing passes
        ok_good, errs_good = store.verify_equation_role_tree("M_tot = F_tip * L_beam + F_bolt * d_bolt", slots)
        self.assertTrue(ok_good, errs_good)

        # Swapped pairing with BOTH variables still present in equation -> CAUGHT by AST check!
        ok_bad, errs_bad = store.verify_equation_role_tree("M_tot = F_bolt * L_beam + F_tip * d_bolt", slots)
        self.assertFalse(ok_bad)
        self.assertTrue(any("term-pairing" in e.lower() for e in errs_bad))

        # Numerator/denominator swap with BOTH variables present: COP_c = W_comp / Q_evap -> CAUGHT!
        hstore = OrthogonalStructureStore(payload_dim=8, seed=101)
        hstore.bind("evap", "heat", "Q_evap", "W", 8000.0)
        hstore.bind("comp", "power", "W_comp", "W", 2000.0)
        hstore.bind("tank", "inflow", "Q_in", "W", 5000.0)
        hstore.bind("tank", "outflow", "Q_loss", "W", 1000.0)
        hstore.build_superposition()

        cop_slots = [
            RoleSlotConstraint("evap", "heat", position="numerator"),
            RoleSlotConstraint("comp", "power", position="denominator"),
        ]
        self.assertTrue(hstore.verify_equation_role_tree("COP_c = Q_evap / W_comp", cop_slots)[0])
        ok_inv, errs_inv = hstore.verify_equation_role_tree("COP_c = W_comp / Q_evap", cop_slots)
        self.assertFalse(ok_inv)
        self.assertTrue(any("numerator/denominator" in e.lower() for e in errs_inv))

        # Sign-polarity swap with BOTH variables present: dE_dt = Q_loss - Q_in -> CAUGHT!
        pol_slots = [
            RoleSlotConstraint("tank", "inflow", position="positive_term"),
            RoleSlotConstraint("tank", "outflow", position="negative_term"),
        ]
        self.assertTrue(hstore.verify_equation_role_tree("dE_dt = Q_in - Q_loss", pol_slots)[0])
        ok_pol, errs_pol = hstore.verify_equation_role_tree("dE_dt = Q_loss - Q_in", pol_slots)
        self.assertFalse(ok_pol)
        self.assertTrue(any("sign-polarity" in e.lower() for e in errs_pol))

        # P0-3 regressions: UnaryOp in numerator/denominator & negative product/sum denominators
        self.assertTrue(hstore.verify_equation_role_tree("COP_c = -(Q_evap / W_comp)", cop_slots)[0])
        self.assertFalse(hstore.verify_equation_role_tree("COP_c = -(W_comp / Q_evap)", cop_slots)[0])

        tstore = OrthogonalStructureStore(payload_dim=8, seed=102)
        tstore.bind("sup", "temp", "T_sup", "K", 310.0)
        tstore.bind("room", "temp", "T_room", "K", 295.0)
        tstore.bind("wall", "res1", "R_th", "K/W", 0.05)
        tstore.bind("wall", "res2", "R_2", "K/W", 0.05)
        tstore.build_superposition()
        tslots = [
            RoleSlotConstraint("sup", "temp", position="positive_term"),
            RoleSlotConstraint("room", "temp", position="negative_term"),
        ]
        # Negative product/sum denominators invert numerator sign polarity!
        self.assertFalse(tstore.verify_equation_role_tree("Q = (T_sup - T_room) / (-1 * R_th)", tslots)[0])
        self.assertFalse(tstore.verify_equation_role_tree("Q = (T_sup - T_room) / (-2 * R_th)", tslots)[0])
        self.assertFalse(tstore.verify_equation_role_tree("Q = (T_sup - T_room) / (-R_th - R_2)", tslots)[0])
        # Double negation via negative denominator restores +(T_sup - T_room)/R_th -> PASSES!
        self.assertTrue(tstore.verify_equation_role_tree("Q = (T_room - T_sup) / (-1 * R_th)", tslots)[0])
        self.assertTrue(tstore.verify_equation_role_tree("Q = (T_sup - T_room) / ((-R_th) * (-R_2))", tslots)[0])


class TestBatchCustomRulesAndRestAPI(unittest.TestCase):
    def test_custom_rules_and_batch_downloadable_report(self) -> None:
        rule = CustomRule(
            rule_id="max_pressure_ratio",
            description="Single-stage compressor pressure ratio <= 5.0",
            lhs="P_dis / P_suc",
            operator="<=",
            rhs="5.0",
        )
        batch = verify_batch(
            [
                {
                    "id": "B-01",
                    "domain": "thermo_hvac",
                    "equation": "Q_dot = h_conv * A_area * (T1 - T2)",
                    "variables": {
                        "Q_dot": {"unit": "W", "value": 5000.0},
                        "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                        "A_area": {"unit": "m^2", "value": 2.0},
                        "T1": {"unit": "K", "value": 350.0},
                        "T2": {"unit": "K", "value": 300.0},
                    },
                },
                {
                    "id": "B-02",
                    "domain": "thermo_hvac",
                    "equation": "r_p = P_dis / P_suc",
                    "variables": {
                        "r_p": {"unit": "1", "value": 6.0},
                        "P_dis": {"unit": "kPa", "value": 2400.0},
                        "P_suc": {"unit": "kPa", "value": 400.0},
                    },
                },
            ],
            custom_rules=[rule],
        )
        self.assertEqual(batch.counts["VERIFIED"], 1)
        self.assertEqual(batch.counts["ERROR_DETECTED"], 1)
        self.assertIn("max_pressure_ratio", batch.items[1].report.explanation)
        with tempfile.TemporaryDirectory() as tmp:
            p = batch.save_report(Path(tmp) / "audit.md", fmt="markdown")
            self.assertTrue(p.is_file())
            self.assertIn("Batch Verification Audit Report", p.read_text(encoding="utf-8"))

    def test_standardized_rest_api_routes(self) -> None:
        code, _, data = dispatch_api_request("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data)["version"], __version__)

        code_d, _, data_d = dispatch_api_request("GET", "/v1/domains")
        self.assertEqual(code_d, 200)
        doms = json.loads(data_d)["domains"]
        for expected in ("thermo_hvac", "mechanics_structures", "electrical_circuits", "fluid_systems"):
            self.assertIn(expected, doms)

        payload = json.dumps({
            "equation": "Q_dot = h_conv * A_area * (T1 - T2)",
            "variables": {
                "Q_dot": {"unit": "W", "value": 5000.0},
                "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                "A_area": {"unit": "m^2", "value": 2.0},
                "T1": {"unit": "K", "value": 350.0},
                "T2": {"unit": "K", "value": 300.0},
            },
        }).encode("utf-8")
        code_v, _, data_v = dispatch_api_request("POST", "/v1/verify", payload)
        self.assertEqual(code_v, 200)
        self.assertEqual(json.loads(data_v)["status"], "VERIFIED")

        code_404, _, _ = dispatch_api_request("GET", "/v1/nonexistent")
        self.assertEqual(code_404, 404)


class TestThreeNewDomainPackages(unittest.TestCase):
    def test_mechanics_structures_valid_yield_and_role_swap(self) -> None:
        # Valid bending stress within elastic yield limit
        rep_ok = verify_engineering_answer(
            "sigma_b = M_wall * c_dist / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 80e6),
                "M_wall": VariableSpec("N*m", 8000.0),
                "c_dist": VariableSpec("m", 0.05),
                "I_xx": VariableSpec("m^4", 5e-6),
                "sigma_y": VariableSpec("Pa", 250e6),
                "SF": VariableSpec("1", 2.0),
            },
            domain="mechanics_structures",
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        # Yield violation (sigma_b = 180 MPa > allowable 250/2 = 125 MPa)
        rep_yield = verify_engineering_answer(
            "sigma_b = M_wall * c_dist / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 180e6),
                "M_wall": VariableSpec("N*m", 18000.0),
                "c_dist": VariableSpec("m", 0.05),
                "I_xx": VariableSpec("m^4", 5e-6),
                "sigma_y": VariableSpec("Pa", 250e6),
                "SF": VariableSpec("1", 2.0),
            },
            domain="mechanics_structures",
        )
        self.assertEqual(rep_yield.status, "ERROR_DETECTED")
        self.assertIn("yield", rep_yield.explanation.lower())

        # Same-unit role swap caught via orthogonal_store
        store = OrthogonalStructureStore(payload_dim=8, seed=11)
        store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
        store.bind("flange_bolt", "force", "F_bolt", "N", 4000.0)
        store.bind("beam_root", "moment", "M_wall", "N*m", 8000.0)
        store.bind("beam", "length", "L_beam", "m", 2.0)
        store.build_superposition()

        rep_swap = verify_engineering_answer(
            "M_wall = F_bolt * L_beam",
            {
                "M_wall": VariableSpec("N*m", 8000.0),
                "F_bolt": VariableSpec("N", 4000.0),
                "L_beam": VariableSpec("m", 2.0),
            },
            domain="mechanics_structures",
            assumptions={
                "orthogonal_store": store,
                "required_roles": [("beam_root", "moment"), ("beam_tip", "force"), ("beam", "length")],
            },
        )
        self.assertEqual(rep_swap.status, "ERROR_DETECTED")
        self.assertEqual(rep_swap.checks["dimensions"].status, "passed")
        self.assertEqual(rep_swap.checks["physical_constraints"].status, "failed")

    def test_electrical_circuits_valid_kcl_and_nonlinear_guard(self) -> None:
        rep_ok = verify_engineering_answer(
            "P_R2 = I_b1^2 * R_2",
            {
                "P_R2": VariableSpec("W", 0.12),
                "I_b1": VariableSpec("A", 0.02),
                "R_2": VariableSpec("Ohm", 300.0),
                "I_src": VariableSpec("A", 0.03),
                "I_b2": VariableSpec("A", 0.01),
            },
            domain="electrical_circuits",
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        # KCL mismatch (I_src=0.05 != 0.02 + 0.01)
        rep_kcl = verify_engineering_answer(
            "P_R2 = I_b1^2 * R_2",
            {
                "P_R2": VariableSpec("W", 0.12),
                "I_b1": VariableSpec("A", 0.02),
                "R_2": VariableSpec("Ohm", 300.0),
                "I_src": VariableSpec("A", 0.05),
                "I_b2": VariableSpec("A", 0.01),
            },
            domain="electrical_circuits",
        )
        self.assertEqual(rep_kcl.status, "ERROR_DETECTED")
        self.assertIn("kcl", rep_kcl.explanation.lower())

        # Linear DC violation when linear_dc=False
        rep_nl = verify_engineering_answer(
            "V_R1 = I_src * R_1",
            {"V_R1": VariableSpec("V", 6.0), "I_src": VariableSpec("A", 0.03), "R_1": VariableSpec("Ohm", 200.0)},
            domain="electrical_circuits",
            assumptions={"linear_dc": False},
        )
        self.assertEqual(rep_nl.status, "ERROR_DETECTED")
        self.assertIn("linear dc", rep_nl.explanation.lower())

    def test_fluid_systems_valid_reynolds_and_pump_2nd_law(self) -> None:
        rep_ok = verify_engineering_answer(
            "h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / (2 * g))",
            {
                "h_f": VariableSpec("m", 0.02 * (100.0 / 0.16) * (4.0 / (2.0 * 9.81))),
                "f_darcy": VariableSpec("1", 0.02),
                "L_pipe": VariableSpec("m", 100.0),
                "D_pipe": VariableSpec("m", 0.16),
                "v_1": VariableSpec("m/s", 2.0),
                "g": VariableSpec("m/s^2", 9.81),
            },
            domain="fluid_systems",
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        # Laminar friction law f = 64/Re applied to turbulent Re = 200,000
        rep_lam = verify_engineering_answer(
            "f_darcy = 64 / Re",
            {"f_darcy": VariableSpec("1", 64.0 / 200000.0), "Re": VariableSpec("1", 200000.0)},
            domain="fluid_systems",
        )
        self.assertEqual(rep_lam.status, "ERROR_DETECTED")
        self.assertIn("turbulent", rep_lam.explanation.lower())

        # 2nd-Law pump power violation (P_shaft < P_hyd)
        rep_pump = verify_engineering_answer(
            "P_hyd = rho * g * Q_vol * H_pump",
            {
                "P_hyd": VariableSpec("W", 9810.0),
                "P_shaft": VariableSpec("W", 8000.0),
                "rho": VariableSpec("kg/m^3", 1000.0),
                "g": VariableSpec("m/s^2", 9.81),
                "Q_vol": VariableSpec("m^3/s", 0.05),
                "H_pump": VariableSpec("m", 20.0),
            },
            domain="fluid_systems",
        )
        self.assertEqual(rep_pump.status, "ERROR_DETECTED")
        self.assertIn("pump", rep_pump.explanation.lower())

    def test_dimensional_before_numerical_invariant_all_four_domains(self) -> None:
        cases = [
            ("thermo_hvac", "Q_dot = h_conv * (T1 - T2)", {
                "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
            }),
            ("mechanics_structures", "sigma_b = M_wall / I_xx", {
                "sigma_b": VariableSpec("Pa", 80e6), "M_wall": VariableSpec("N*m", 8000.0),
                "I_xx": VariableSpec("m^4", 5e-6),
            }),
            ("electrical_circuits", "P_R2 = I_b1 * R_2", {
                "P_R2": VariableSpec("W", 0.12), "I_b1": VariableSpec("A", 0.02),
                "R_2": VariableSpec("Ohm", 300.0),
            }),
            ("fluid_systems", "h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / 2)", {
                "h_f": VariableSpec("m", 2.55), "f_darcy": VariableSpec("1", 0.02),
                "L_pipe": VariableSpec("m", 100.0), "D_pipe": VariableSpec("m", 0.16),
                "v_1": VariableSpec("m/s", 2.0),
            }),
        ]
        for dom, eq, vs in cases:
            with self.subTest(domain=dom):
                rep = verify_engineering_answer(eq, vs, domain=dom)
                self.assertEqual(rep.status, "ERROR_DETECTED")
                self.assertEqual(rep.checks["dimensions"].status, "failed")
                self.assertEqual(rep.checks["numerical"].status, "unverified")
                self.assertNotIn("%", rep.checks["numerical"].summary)


if __name__ == "__main__":
    unittest.main()
