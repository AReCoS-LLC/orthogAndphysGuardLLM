# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for the runtime check at the calculation step (``orthog_physguard.calcStepCheck``)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    CalcSession,
    OrthogonalStructureStore,
    PhysGuardRejection,
    RoleSlotConstraint,
    __version__,
    verify_certificate_file,
)

CFM = 0.00047194744320000004
GPM = 6.30901964e-05


def _airInputs():
    return {"V_air": (2000.0, "cfm"), "rho_air": (1.2, "kg/m^3"), "cp_air": (1006.0, "J/(kg*K)"),
            "T_return": (75.0, "degF"), "T_supply": (55.0, "degF")}


class TestCalcStepCheck(unittest.TestCase):

    def test_correct_field_unit_step_is_verified_and_returns_value(self) -> None:
        calc = CalcSession("t", domain="thermo_hvac")
        q = 2000.0 * CFM * 1.2 * 1006.0 * (75.0 - 55.0) * 5 / 9
        out = calc.check("load", "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
                         inputs=_airInputs(), output=("Q_sens", q, "W"))
        self.assertAlmostEqual(out, q)
        self.assertEqual(calc.records[0].outcome, "verified")
        self.assertEqual(calc.summary()["verified"], 1)

    def test_wrong_conversion_is_caught_even_when_code_matches_its_equation(self) -> None:
        # degF difference used as kelvin (5/9 missing) in code AND equation: the computed value agrees with
        # the wrong equation, so only the units-only structure pass can catch it.
        calc = CalcSession("t", domain="thermo_hvac")
        qWrong = 2000.0 * CFM * 1.2 * 1006.0 * (75.0 - 55.0)
        with self.assertRaises(PhysGuardRejection) as cm:
            calc.check("load", "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply)",
                       inputs=_airInputs(), output=("Q_sens", qWrong, "W"))
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "ERROR_DETECTED")
        self.assertEqual(cm.exception.report.status, "ERROR_DETECTED")
        self.assertNotIn(cm.exception.record.structureStatus, ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED"))
        self.assertTrue(any(e.startswith("structure:") for e in cm.exception.record.errors))

    def test_code_drift_from_declared_equation_is_caught_by_value_pass(self) -> None:
        calc = CalcSession("t", domain="thermo_hvac")
        pWatts = 20.0 * GPM * 30.0 * 6894.757293168 / (0.7 * 0.9)   # code forgot /1000 for kW
        with self.assertRaises(PhysGuardRejection) as cm:
            calc.check("pump", "P_pump = V_chw * 6.30901964e-05 * dp_pump * 6894.757293168 / (eta_pump * eta_motor) / 1000",
                       inputs={"V_chw": (20.0, "gpm"), "dp_pump": (30.0, "psi"), "eta_pump": (0.7, "1"), "eta_motor": (0.9, "1")},
                       output=("P_pump", pWatts, "kW"))
        rec = cm.exception.record
        self.assertIn(rec.structureStatus, ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED"))
        self.assertEqual(rec.outcome, "rejected")

    def test_record_mode_does_not_raise(self) -> None:
        calc = CalcSession("t", domain="thermo_hvac", onReject="record")
        calc.check("bad", "Q_sens = V_air * rho_air * cp_air * (T_return - T_supply)",
                   inputs=_airInputs(), output=("Q_sens", 1.0, "W"))
        self.assertEqual(calc.summary()["rejected"], 1)

    def test_decorator_checks_every_call(self) -> None:
        calc = CalcSession("t", domain="electrical_circuits")

        @calc.equation("P_w = (I_ma / 1000)^2 * R_ohm", units={"I_ma": "mA", "R_ohm": "Ohm"}, output=("P_w", "W"))
        def shuntPower(I_ma: float, R_ohm: float) -> float:
            return (I_ma / 1000.0) ** 2 * R_ohm

        self.assertAlmostEqual(shuntPower(150.0, 2.0), 0.045)
        self.assertAlmostEqual(shuntPower(I_ma=20.0, R_ohm=300.0), 0.12)
        s = calc.summary()
        self.assertEqual((s["steps"], s["verified"], s["rejected"]), (2, 2, 0))

    def test_physical_prefactor_with_conversion_requires_review_without_law(self) -> None:
        # P0-3 regression: without Stage 5 governingLaw, Pass 1's literal-to-prefactor attribution
        # (sqrt(3)) cannot be discharged by code-computed Pass 2 output, so it must remain needsReview.
        calc = CalcSession("t", domain="electrical_circuits")
        i = 25.0 * 1000.0 / (3.0 ** 0.5 * 460.0 * 0.85)
        calc.check("current", "I_line = P_kw * 1000 / (sqrt(3) * V_ll * pf)",
                   inputs={"P_kw": (25.0, "kW"), "V_ll": (460.0, "V"), "pf": (0.85, "1")}, output=("I_line", i, "A"))
        rec = calc.records[0]
        self.assertEqual(rec.outcome, "needsReview")
        self.assertEqual(rec.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertEqual(rec.structureStatus, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertTrue(any("physical prefactor" in u and "3" in u for u in rec.unverifiedAspects))

    def test_double_conversion_and_field_unit_empirical_multiplier_never_verified(self) -> None:
        # P0-3 regression: L_in = L_ft * 12 * 12 (12x bug) and field-unit empirical 1.7 multiplier
        # must NEVER return VERIFIED; they must be flagged needsReview and rejected under rejectNeedsReview=True.
        calc = CalcSession("t", domain="mechanics_structures")
        calc.check("doubleConv", "L_in = L_ft * 12 * 12",
                   inputs={"L_ft": (2.0, "ft")}, output=("L_in", 288.0, "in"))
        rec = calc.records[0]
        self.assertEqual(rec.outcome, "needsReview")
        self.assertEqual(rec.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertTrue(any("12" in u for u in rec.unverifiedAspects))

        qEmp = 1.7 * 2000.0 * CFM * 1.2 * 1006.0 * (75.0 - 55.0) * 5 / 9
        calcStrict = CalcSession("t", domain="thermo_hvac", rejectNeedsReview=True)
        with self.assertRaises(PhysGuardRejection) as cm:
            calcStrict.check(
                "empField",
                "Q_sens = 1.7 * V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
                inputs=_airInputs(),
                output=("Q_sens", qEmp, "W"),
            )
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

    def test_calc_session_role_slot_constraints_catch_same_unit_mass_flow_swap(self) -> None:
        store = OrthogonalStructureStore(payload_dim=8, seed=77)
        store.bind("coil_air", "effective_mass_flow", "m_dot_air_eff", "kg/s", 0.42)
        store.bind("coil_air", "nominal_mass_flow", "m_dot_air_nom", "kg/s", 0.60)
        store.bind("air", "specific_heat", "c_p_air", "J/(kg*K)", 1006.0)
        store.bind("supply_air", "temperature", "T_sup", "K", 308.15)
        store.bind("room_air", "temperature", "T_room", "K", 294.15)
        store.build_superposition()

        slots = [
            RoleSlotConstraint("coil_air", "effective_mass_flow", position="paired_with", partner_role=("air", "specific_heat")),
            RoleSlotConstraint("supply_air", "temperature", position="positive_term"),
            RoleSlotConstraint("room_air", "temperature", position="negative_term"),
        ]

        calc = CalcSession("coil_check", domain="thermo_hvac")
        q_eff = 0.42 * 1006.0 * (308.15 - 294.15)
        out = calc.check(
            "coilSensibleOk",
            "Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)",
            inputs={
                "m_dot_air_eff": (0.42, "kg/s"),
                "c_p_air": (1006.0, "J/(kg*K)"),
                "T_sup": (308.15, "K"),
                "T_room": (294.15, "K"),
            },
            output=("Q_sup", q_eff, "W"),
            assumptions={"orthogonal_store": store},
            roleSlotConstraints=slots,
        )
        self.assertAlmostEqual(out, q_eff)
        self.assertEqual(calc.records[0].outcome, "verified")

        # Even when computed code matches m_dot_air_nom numerically, Cl(N,0) AST rejects the role swap!
        q_nom = 0.60 * 1006.0 * (308.15 - 294.15)
        with self.assertRaises(PhysGuardRejection) as cm:
            calc.check(
                "coilSensibleSwapped",
                "Q_sup = m_dot_air_nom * c_p_air * (T_sup - T_room)",
                inputs={
                    "m_dot_air_nom": (0.60, "kg/s"),
                    "c_p_air": (1006.0, "J/(kg*K)"),
                    "T_sup": (308.15, "K"),
                    "T_room": (294.15, "K"),
                },
                output=("Q_sup", q_nom, "W"),
                assumptions={"orthogonal_store": store},
                roleSlotConstraints=slots,
            )
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "ERROR_DETECTED")
        self.assertTrue(any("1.7" in u for u in cm.exception.record.unverifiedAspects))

    def test_auto_convention_locks_pass2_to_pass1_and_catches_missing_conversion(self) -> None:
        # P0-1 regression: under unitConvention="auto", Pass 1 accepts pure-symbol mixed-unit equations
        # only under "quantity"; Pass 2 must lock to "quantity" so buggy raw output (3,814x too large)
        # is rejected while genuine quantity-calculus output passes.
        calcBad = CalcSession("t", domain="thermo_hvac", unitConvention="auto")
        qBuggy = 2000.0 * 1.2 * 1006.0 * (75.0 - 55.0)
        with self.assertRaises(PhysGuardRejection) as cm:
            calcBad.check("load", "Q_sens = V_air * rho_air * cp_air * (T_return - T_supply)",
                          inputs=_airInputs(), output=("Q_sens", qBuggy, "W"))
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "ERROR_DETECTED")

        calcOk = CalcSession("t", domain="electrical_circuits", unitConvention="auto")
        vOut = calcOk.check("ohm", "V_v = I_ma * R_ohm",
                            inputs={"I_ma": (20.0, "mA"), "R_ohm": (300.0, "Ohm")}, output=("V_v", 6.0, "V"))
        self.assertAlmostEqual(vOut, 6.0)
        self.assertEqual(calcOk.records[0].outcome, "verified")
        self.assertEqual(calcOk.records[0].unitConventionMatched, "quantity")

    def test_single_equality_and_output_reference_are_enforced(self) -> None:
        # P0-2 regression: missing '=', chained '=', and unreferenced output must all be refused.
        calc = CalcSession("t", domain="mechanics_structures")
        with self.assertRaises(ValueError):
            calc.check("noEq", "A * B", inputs={"A": (2.0, "m"), "B": (3.0, "m")}, output=("C", 999.0, "m^2"))
        with self.assertRaises(ValueError):
            calc.check("chained", "A = 999 * B = C", inputs={"A": (2.0, "m"), "B": (2.0, "m")}, output=("C", 2.0, "m"))
        with self.assertRaises(ValueError):
            calc.check("unusedOut", "A = B", inputs={"A": (1.0, "m"), "B": (1.0, "m")}, output=("C", 999.0, "kg"))

    @unittest.skipUnless(importlib.util.find_spec("sympy") is not None, "SymPy not installed")
    def test_governing_law_passing_and_failing_in_calc_session(self) -> None:
        # P1-2 regression: Stage 5 governingLaw verifies canonical prefactors (sqrt(3)) in quantity mode
        # and rejects wrong physical form (missing sqrt(3)) even when code agrees with its wrong equation.
        calc = CalcSession("t", domain="electrical_circuits")
        iGood = 25.0 * 1000.0 / (3.0 ** 0.5 * 460.0 * 0.85)
        calc.check(
            "currentOk",
            "I_line = P_kw / (sqrt(3) * V_ll * pf)",
            inputs={"P_kw": (25.0, "kW"), "V_ll": (460.0, "V"), "pf": (0.85, "1")},
            output=("I_line", iGood, "A"),
            unitConvention="quantity",
            governingLaw="three_phase_real_power",
            lawSymbolMap={"P_kw": "P_3ph", "V_ll": "V_ll", "I_line": "I_line", "pf": "PF"},
        )
        self.assertEqual(calc.records[0].outcome, "verified")
        self.assertEqual(calc.records[0].status, "VERIFIED")

        iBad = 25.0 * 1000.0 / (460.0 * 0.85)   # missing sqrt(3) in code AND equation
        with self.assertRaises(PhysGuardRejection) as cm:
            calc.check(
                "currentNoSqrt3",
                "I_line = P_kw / (V_ll * pf)",
                inputs={"P_kw": (25.0, "kW"), "V_ll": (460.0, "V"), "pf": (0.85, "1")},
                output=("I_line", iBad, "A"),
                unitConvention="quantity",
                governingLaw="three_phase_real_power",
                lawSymbolMap={"P_kw": "P_3ph", "V_ll": "V_ll", "I_line": "I_line", "pf": "PF"},
            )
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "ERROR_DETECTED")

    def test_decorator_requires_units_for_all_parameters_and_rejects_variadic(self) -> None:
        calc = CalcSession("t")
        with self.assertRaises(ValueError):
            @calc.equation("y = a * b", units={"a": "m"}, output=("y", "m^2"))
            def f(a: float, b: float) -> float:
                return a * b
        with self.assertRaises(ValueError):
            @calc.equation("y = a * b", units={"a": "m", "b": "m"}, output=("y", "m^2"))
            def g(a: float, *args: float) -> float:
                return a * args[0]

    def test_missing_input_value_is_refused(self) -> None:
        calc = CalcSession("t")
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (None, "m"), "b": (2.0, "m")}, output=("y", 1.0, "m^2"))

    def test_bundle_files_manifest_and_certificates(self) -> None:
        calc = CalcSession("bundle test", domain="thermo_hvac")
        q = 2000.0 * CFM * 1.2 * 1006.0 * (75.0 - 55.0) * 5 / 9
        calc.check("load", "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
                   inputs=_airInputs(), output=("Q_sens", q, "W"))
        with tempfile.TemporaryDirectory() as td:
            out = calc.writeBundle(td)
            manifest = json.loads((out / "manifest.sha256.json").read_text(encoding="utf-8"))
            self.assertIn("calcLog.json", manifest)
            self.assertIn("calcReport.md", manifest)
            for rel, digest in manifest.items():
                self.assertEqual(hashlib.sha256((out / rel).read_bytes()).hexdigest(), digest)
            cert = out / calc.records[0].certificateFile
            res = verify_certificate_file(cert)
            self.assertTrue(res.authentic)
            self.assertEqual(res.status, "VERIFIED")

    def test_wrong_integer_conversion_factor_caught_by_structure_pass(self) -> None:
        # Review P0-1 regression: ft^3/min -> m^3/s factor missing /60, with the code agreeing with its
        # equation. Only the units-only structure pass can catch it.
        calc = CalcSession("t", domain="fluid_systems")
        vWrong = 2000.0 * 0.0283168466
        with self.assertRaises(PhysGuardRejection):
            calc.check("flow", "V_m3s = V_cfm * 0.0283168466",
                       inputs={"V_cfm": (2000.0, "cfm")}, output=("V_m3s", vWrong, "m^3/s"))

    def test_record_mode_structure_rejection_writes_honest_failed_certificate(self) -> None:
        # Regression: in onReject="record" mode, a step rejected by Pass 1 (structure) whose computed
        # output agrees with its own wrong equation must NOT record status="VERIFIED" or emit a green
        # VERIFIED HTML certificate.
        calc = CalcSession("pilot", domain="thermo_hvac", onReject="record")
        qWrong = 2000.0 * CFM * 1.2 * 1006.0 * (75.0 - 55.0)
        calc.check("load", "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply)",
                   inputs=_airInputs(), output=("Q_sens", qWrong, "W"))
        rec = calc.records[0]
        self.assertEqual(rec.outcome, "rejected")
        self.assertEqual(rec.status, "ERROR_DETECTED")
        self.assertIsNone(rec.unitConventionMatched)
        with tempfile.TemporaryDirectory() as td:
            stale = Path(td) / "unrelated.txt"
            stale.write_text("keep me out of manifest", encoding="utf-8")
            out = calc.writeBundle(td)
            manifest = json.loads((out / "manifest.sha256.json").read_text(encoding="utf-8"))
            self.assertNotIn("unrelated.txt", manifest)
            certRes = verify_certificate_file(out / rec.certificateFile)
            self.assertTrue(certRes.authentic, certRes.errors)
            self.assertEqual(certRes.status, "ERROR_DETECTED")
            # P0-4 regression: failed certificate must not claim "Independent recomputation passed"
            certHtml = (out / rec.certificateFile).read_text(encoding="utf-8")
            self.assertNotIn("Independent recomputation passed", certHtml)
            # P1-1 regression: verifierVersion present in calcLog.json summary
            logData = json.loads((out / "calcLog.json").read_text(encoding="utf-8"))
            self.assertEqual(logData["summary"]["verifierVersion"], __version__)
            # P1-3 regression: Markdown table has single-line rows (no embedded newlines)
            md = calc.toMarkdown()
            tableRows = [ln for ln in md.splitlines() if ln.startswith("| 1 |")]
            self.assertEqual(len(tableRows), 1)

    def test_non_finite_bool_and_invalid_convention_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            CalcSession("t", unitConvention="bogus")
        calc = CalcSession("t")
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (float("nan"), "m"), "b": (2.0, "m")}, output=("y", 1.0, "m^2"))
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (1.0, "m"), "b": (2.0, "m")}, output=("y", float("nan"), "m^2"))
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (1.0, "m"), "b": (2.0, "m")}, output=("y", float("inf"), "m^2"))
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (True, "m"), "b": (2.0, "m")}, output=("y", 2.0, "m^2"))
        with self.assertRaises(ValueError):
            calc.check("x", "y = a * b", inputs={"a": (1.0, "m"), "b": (2.0, "m")}, output=("y", None, "m^2"))

    def test_needs_review_and_reject_needs_review_policy(self) -> None:
        # Unverified dimensionless multiplier (1.7) -> needsReview by default, rejected when rejectNeedsReview=True.
        inputs = {"h_conv": (50.0, "W/(m^2*K)"), "A_area": (2.0, "m^2"), "T1": (350.0, "K"), "T2": (300.0, "K")}
        q = 1.7 * 50.0 * 2.0 * (350.0 - 300.0)
        calcAllow = CalcSession("t", domain="thermo_hvac", rejectNeedsReview=False)
        out = calcAllow.check("emp", "Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
                              inputs=inputs, output=("Q_dot", q, "W"))
        self.assertAlmostEqual(out, q)
        self.assertEqual(calcAllow.records[0].outcome, "needsReview")
        self.assertEqual(calcAllow.records[0].status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertEqual(calcAllow.summary()["needsReview"], 1)

        calcStrict = CalcSession("t", domain="thermo_hvac", rejectNeedsReview=True)
        with self.assertRaises(PhysGuardRejection) as cm:
            calcStrict.check("emp", "Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
                             inputs=inputs, output=("Q_dot", q, "W"))
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

    def test_calc_session_role_slot_constraints_catch_same_unit_mass_flow_swap(self) -> None:
        store = OrthogonalStructureStore(payload_dim=8, seed=77)
        store.bind("coil_air", "effective_mass_flow", "m_dot_air_eff", "kg/s", 0.42)
        store.bind("coil_air", "nominal_mass_flow", "m_dot_air_nom", "kg/s", 0.60)
        store.bind("air", "specific_heat", "c_p_air", "J/(kg*K)", 1006.0)
        store.bind("supply_air", "temperature", "T_sup", "K", 308.15)
        store.bind("room_air", "temperature", "T_room", "K", 294.15)
        store.build_superposition()

        slots = [
            RoleSlotConstraint("coil_air", "effective_mass_flow", position="paired_with", partner_role=("air", "specific_heat")),
            RoleSlotConstraint("supply_air", "temperature", position="positive_term"),
            RoleSlotConstraint("room_air", "temperature", position="negative_term"),
        ]

        calc = CalcSession("coil_check", domain="thermo_hvac")
        q_eff = 0.42 * 1006.0 * (308.15 - 294.15)
        out = calc.check(
            "coilSensibleOk",
            "Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)",
            inputs={
                "m_dot_air_eff": (0.42, "kg/s"),
                "c_p_air": (1006.0, "J/(kg*K)"),
                "T_sup": (308.15, "K"),
                "T_room": (294.15, "K"),
            },
            output=("Q_sup", q_eff, "W"),
            assumptions={"orthogonal_store": store},
            roleSlotConstraints=slots,
        )
        self.assertAlmostEqual(out, q_eff)
        self.assertEqual(calc.records[0].outcome, "verified")

        # Even when computed code matches m_dot_air_nom numerically, Cl(N,0) AST rejects the role swap!
        q_nom = 0.60 * 1006.0 * (308.15 - 294.15)
        with self.assertRaises(PhysGuardRejection) as cm:
            calc.check(
                "coilSensibleSwapped",
                "Q_sup = m_dot_air_nom * c_p_air * (T_sup - T_room)",
                inputs={
                    "m_dot_air_nom": (0.60, "kg/s"),
                    "c_p_air": (1006.0, "J/(kg*K)"),
                    "T_sup": (308.15, "K"),
                    "T_room": (294.15, "K"),
                },
                output=("Q_sup", q_nom, "W"),
                assumptions={"orthogonal_store": store},
                roleSlotConstraints=slots,
            )
        self.assertEqual(cm.exception.record.outcome, "rejected")
        self.assertEqual(cm.exception.record.status, "ERROR_DETECTED")


if __name__ == "__main__":
    unittest.main()
