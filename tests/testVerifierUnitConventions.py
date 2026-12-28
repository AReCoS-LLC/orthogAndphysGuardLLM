# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles unit tests for real-world unit conventions, gauge pressure algebra,
parser continuation, BIPM farad (F vs degF), and analytical prefactors (Tasks 1-6).
"""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import VariableSpec, convert_value, parse_unit, verify_engineering_answer
from orthog_physguard.units import RationalDimVec


class TestUnitConventionsAndRealWorldUnits(unittest.TestCase):
    """Task 1: Explicit quantity vs numeric_value conventions with and without values."""

    def testNumericValueLiteralConversionShuntPower(self) -> None:
        varsShunt = {
            "P_w": VariableSpec("W", 0.045),
            "I_ma": VariableSpec("mA", 150.0),
            "R_ohm": VariableSpec("Ohm", 2.0),
        }
        # Correct numeric_value form with literal /1000
        repRaw = verify_engineering_answer("P_w = (I_ma / 1000)^2 * R_ohm", varsShunt, domain="electrical_circuits")
        self.assertEqual(repRaw.status, "VERIFIED", repRaw.explanation)
        self.assertEqual(repRaw.unit_convention_matched, "numeric_value")
        self.assertIn("No revision needed", repRaw.llm_feedback)

        # Quantity-calculus form accepted under quantity and auto conventions, rejected under numeric_value
        repQty = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm", varsShunt, domain="electrical_circuits", unit_convention="quantity"
        )
        self.assertEqual(repQty.status, "VERIFIED", repQty.explanation)
        self.assertEqual(repQty.unit_convention_matched, "quantity")

        repAuto = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm", varsShunt, domain="electrical_circuits", unit_convention="auto"
        )
        self.assertEqual(repAuto.status, "VERIFIED", repAuto.explanation)
        self.assertEqual(repAuto.unit_convention_matched, "quantity")

        repStrictNum = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm", varsShunt, domain="electrical_circuits", unit_convention="numeric_value"
        )
        self.assertEqual(repStrictNum.status, "ERROR_DETECTED")
        self.assertIsNone(repStrictNum.unit_convention_matched)

        # Wrong conversion factor (/1000 instead of /1000^2) rejected in ALL conventions
        for conv in ("numeric_value", "quantity", "auto"):
            repBad = verify_engineering_answer(
                "P_w = I_ma^2 * R_ohm / 1000", varsShunt, domain="electrical_circuits", unit_convention=conv
            )
            self.assertEqual(repBad.status, "ERROR_DETECTED", f"Expected failure under {conv}")

    def testNumericValueAirflowCfmAndDegF(self) -> None:
        cfmToM3s = 0.00047194744320000004
        qExpected = 2000.0 * cfmToM3s * 1.2 * 1006.0 * (75.0 - 55.0) * 5.0 / 9.0
        varsAir = {
            "Q": VariableSpec("W", qExpected),
            "V_cfm": VariableSpec("cfm", 2000.0),
            "rho": VariableSpec("kg/m^3", 1.2),
            "cp": VariableSpec("J/(kg*K)", 1006.0),
            "T2": VariableSpec("degF", 75.0),
            "T1": VariableSpec("degF", 55.0),
        }
        repOk = verify_engineering_answer(
            "Q = V_cfm * 0.00047194745 * rho * cp * (T2 - T1) * 5 / 9", varsAir, domain="thermo_hvac"
        )
        self.assertEqual(repOk.status, "VERIFIED", repOk.explanation)
        self.assertEqual(repOk.unit_convention_matched, "numeric_value")

        # Missing 5/9 factor (off by 1.8x) rejected under all modes
        for conv in ("numeric_value", "auto"):
            repMiss18 = verify_engineering_answer(
                "Q = V_cfm * 0.00047194745 * rho * cp * (T2 - T1)", varsAir, domain="thermo_hvac", unit_convention=conv
            )
            self.assertEqual(repMiss18.status, "ERROR_DETECTED", f"Missing 5/9 not caught under {conv}")

    def testSeededNoValueConventionChecks(self) -> None:
        # Without numeric values, deterministic seeded sampling validates conversion factors
        varsNoVal = {"P_w": "W", "I_ma": "mA", "R_ohm": "Ohm"}
        repGoodRaw = verify_engineering_answer(
            "P_w = (I_ma / 1000)^2 * R_ohm", varsNoVal, domain="electrical_circuits"
        )
        self.assertEqual(repGoodRaw.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", repGoodRaw.explanation)
        self.assertEqual(repGoodRaw.unit_convention_matched, "numeric_value")

        # Missing 1000x factor rejected without values under numeric_value and auto (wrong /1000)
        repBadFactor = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm / 1000", varsNoVal, domain="electrical_circuits"
        )
        self.assertEqual(repBadFactor.status, "ERROR_DETECTED")
        repBadFactorAuto = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm / 1000", varsNoVal, domain="electrical_circuits", unit_convention="auto"
        )
        self.assertEqual(repBadFactorAuto.status, "ERROR_DETECTED")

        # Missing 5/9 factor (1.8x) rejected without values
        varsAirNoVal = {"Q": "W", "V_cfm": "cfm", "rho": "kg/m^3", "cp": "J/(kg*K)", "T2": "degF", "T1": "degF"}
        repAirOk = verify_engineering_answer(
            "Q = V_cfm * 0.00047194745 * rho * cp * (T2 - T1) * 5 / 9", varsAirNoVal, domain="thermo_hvac"
        )
        self.assertEqual(repAirOk.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", repAirOk.explanation)
        repAirBad = verify_engineering_answer(
            "Q = V_cfm * 0.00047194745 * rho * cp * (T2 - T1)", varsAirNoVal, domain="thermo_hvac"
        )
        self.assertEqual(repAirBad.status, "ERROR_DETECTED")

        # Tons of refrigeration (3.51685) and horsepower (745.7) conversion checks without values
        varsTon = {"Q_tons": "ton_ref", "m_ref": "kg/s", "h2": "kJ/kg", "h1": "kJ/kg"}
        self.assertEqual(
            verify_engineering_answer("Q_tons = m_ref * (h2 - h1) / 3.51685284", varsTon, domain="thermo_hvac").status,
            "DIMENSIONALLY_CONSISTENT_UNVERIFIED",
        )
        self.assertEqual(
            verify_engineering_answer("Q_tons = m_ref * (h2 - h1) / 12000", varsTon, domain="thermo_hvac").status,
            "ERROR_DETECTED",
        )

    def testNoValueFailClosedRejectsWrongSmallIntegerFactorsAndAcceptsExactOnes(self) -> None:
        """P0-1 regression: without values, kappa must equal 1 within rel_tol (no <=64 magic bound)."""
        wrongCases = [
            ("V_m3s = V_cfm * 0.0283168466", {"V_m3s": "m^3/s", "V_cfm": "cfm"}, "fluid_systems"),
            ("L_in = L_ft * 3", {"L_in": "in", "L_ft": "ft"}, "mechanics_structures"),
            ("t_s = t_min * 2", {"t_s": "s", "t_min": "min"}, "mechanics_structures"),
            ("V_m3h = V_m3s * 60", {"V_m3h": "m^3/h", "V_m3s": "m^3/s"}, "fluid_systems"),
        ]
        for eq, vs, dom in wrongCases:
            rep = verify_engineering_answer(eq, vs, domain=dom)
            self.assertEqual(rep.status, "ERROR_DETECTED", f"Expected ERROR_DETECTED on '{eq}', got {rep.status}")
            self.assertIn("residual scale factor", rep.explanation.lower())
            self.assertIn("governing_law", rep.explanation)

        rightCases = [
            ("V_m3s = V_cfm * 0.00047194745", {"V_m3s": "m^3/s", "V_cfm": "cfm"}, "fluid_systems"),
            ("L_in = L_ft * 12", {"L_in": "in", "L_ft": "ft"}, "mechanics_structures"),
            ("t_s = t_min * 60", {"t_s": "s", "t_min": "min"}, "mechanics_structures"),
            ("V_m3h = V_m3s * 3600", {"V_m3h": "m^3/h", "V_m3s": "m^3/s"}, "fluid_systems"),
        ]
        for eq, vs, dom in rightCases:
            rep = verify_engineering_answer(eq, vs, domain=dom)
            self.assertEqual(
                rep.status,
                "DIMENSIONALLY_CONSISTENT_UNVERIFIED",
                f"Expected accepted without values on '{eq}', got {rep.status}: {rep.explanation}",
            )
            self.assertEqual(rep.unit_convention_matched, "numeric_value")

    def testRetryFeedbackStatesOnlyActiveConvention(self) -> None:
        """P1-1 regression: retry feedback must state only the active convention with an example."""
        varsBad = {"P_w": VariableSpec("W", 0.045), "I_ma": VariableSpec("mA", 150.0), "R_ohm": VariableSpec("Ohm", 2.0)}
        repNum = verify_engineering_answer("P_w = I_ma^2 * R_ohm", varsBad, domain="electrical_circuits")
        self.assertEqual(repNum.status, "ERROR_DETECTED")
        self.assertIn("Active convention: numeric_value", repNum.llm_feedback)
        self.assertNotIn("both quantity equations", repNum.llm_feedback.lower())
        self.assertIn("(I_ma / 1000)^2 * R_ohm", repNum.llm_feedback)

        repQty = verify_engineering_answer(
            "P_w = (I_ma / 1000)^2 * R_ohm", varsBad, domain="electrical_circuits", unit_convention="quantity"
        )
        self.assertEqual(repQty.status, "ERROR_DETECTED")
        self.assertIn("Active convention: quantity", repQty.llm_feedback)
        self.assertNotIn("Active convention: numeric_value", repQty.llm_feedback)

        repAuto = verify_engineering_answer(
            "P_w = I_ma^2 * R_ohm / 1000", varsBad, domain="electrical_circuits", unit_convention="auto"
        )
        self.assertEqual(repAuto.status, "ERROR_DETECTED")
        self.assertIn("Active convention: auto", repAuto.llm_feedback)

    def testAffineSpanTransducerCalibrationAndRejectBareOffset(self) -> None:
        varsTx = {
            "p_meas": VariableSpec("kPa", 500.0),
            "p_lo": VariableSpec("kPa", 0.0),
            "p_hi": VariableSpec("kPa", 1000.0),
            "I_loop": VariableSpec("mA", 12.0),
        }
        repTx = verify_engineering_answer(
            "p_meas = p_lo + (p_hi - p_lo) * (I_loop - 4) / (20 - 4)", varsTx, domain="electrical_circuits"
        )
        self.assertEqual(repTx.status, "VERIFIED", repTx.explanation)

        # Bare literal added to dimensional quantity WITHOUT span divisor MUST still be rejected
        repBareOffset = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2) + 5",
            {
                "Q_dot": VariableSpec("W", 5005.0),
                "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0),
                "T1": VariableSpec("K", 350.0),
                "T2": VariableSpec("K", 300.0),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(repBareOffset.status, "ERROR_DETECTED")
        self.assertFalse(repBareOffset.dimensional_consistent)


class TestGaugePressureAlgebraAndParserFix(unittest.TestCase):
    """Tasks 2 & 3: Gauge pressure difference algebra, user p_atm, and parser continuation."""

    def testGaugePlusAbsoluteProducesAbsoluteAndHonorsUserPatm(self) -> None:
        # Custom high-altitude p_atm = 12.2 psia (Denver) — must NOT silently add 14.696 psia!
        pAtmCustom = 12.2
        crExpected = (250.0 + pAtmCustom) / (60.0 + pAtmCustom)
        repCr = verify_engineering_answer(
            "CR_comp = (p_dis + p_atm) / (p_suc + p_atm)",
            {
                "CR_comp": VariableSpec("1", crExpected),
                "p_dis": VariableSpec("psig", 250.0),
                "p_suc": VariableSpec("psig", 60.0),
                "p_atm": VariableSpec("psia", pAtmCustom),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(repCr.status, "VERIFIED", repCr.explanation)
        self.assertFalse(any("101325" in m for m in repCr.missing_context))

        # Ratio of gauge pressures MUST still fail
        repBadRatio = verify_engineering_answer(
            "CR_comp = p_dis / p_suc",
            {
                "CR_comp": VariableSpec("1", 250.0 / 60.0),
                "p_dis": VariableSpec("psig", 250.0),
                "p_suc": VariableSpec("psig", 60.0),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(repBadRatio.status, "ERROR_DETECTED")
        self.assertIn("gauge pressure", repBadRatio.explanation.lower())

        # Adding two gauge pressures MUST still fail
        repAddTwoGauge = verify_engineering_answer(
            "p_tot = p_1 + p_2",
            {"p_tot": VariableSpec("psia", 200.0), "p_1": VariableSpec("psig", 100.0), "p_2": VariableSpec("psig", 100.0)},
            domain="fluid_systems",
        )
        self.assertEqual(repAddTwoGauge.status, "ERROR_DETECTED")
        self.assertIn("gauge pressure", repAddTwoGauge.explanation.lower())

    def testGaugeTimesNonPressureMechanicalForceAndHydraulicPower(self) -> None:
        # Net piston force F = p_g * A (gauge pressure is net pressure across piston facing atmosphere!)
        pGPa = 200e3  # 200 kPag
        areaM2 = 0.01
        repPiston = verify_engineering_answer(
            "F_net = p_g * A_piston * 1000",
            {
                "F_net": VariableSpec("N", pGPa * areaM2),
                "p_g": VariableSpec("kPag", 200.0),
                "A_piston": VariableSpec("m^2", areaM2),
            },
            domain="mechanics_structures",
        )
        self.assertEqual(repPiston.status, "VERIFIED", repPiston.explanation)

        # Pure quantity form F_net = p_g * A_piston under quantity convention
        repPistonQty = verify_engineering_answer(
            "F_net = p_g * A_piston",
            {
                "F_net": VariableSpec("N", pGPa * areaM2),
                "p_g": VariableSpec("kPag", 200.0),
                "A_piston": VariableSpec("m^2", areaM2),
            },
            domain="mechanics_structures",
            unit_convention="quantity",
        )
        self.assertEqual(repPistonQty.status, "VERIFIED", repPistonQty.explanation)

    def testGaugeInIdealGasFlaggedAndParserDoesNotEmitTrailingSlashSyntaxError(self) -> None:
        # Task 3 regression test: y = p_g * b / c with gauge pressure in ideal gas MUST report
        # gauge pressure error, NEVER "Syntax error: Unexpected trailing token '/'".
        repIdealBad = verify_engineering_answer(
            "m_air = p_g * V_tank / (R_air * (T_tank + 273.15))",
            {
                "m_air": VariableSpec("kg", 1.40529),
                "p_g": VariableSpec("kPag", 500.0),
                "V_tank": VariableSpec("L", 200.0),
                "R_air": VariableSpec("J/(kg*K)", 287.05),
                "T_tank": VariableSpec("degC", 25.0),
            },
            domain="fluid_systems",
        )
        self.assertEqual(repIdealBad.status, "ERROR_DETECTED")
        self.assertEqual(repIdealBad.checks["syntax"].status, "passed")
        self.assertNotIn("Unexpected trailing token", repIdealBad.explanation)
        self.assertIn("gauge pressure", repIdealBad.explanation.lower())

        # Fixed ideal-gas equation with p_g + p_atm and T_tank + 273.15 MUST pass VERIFIED!
        mExpected = (500.0 + 101.325) * 200.0 / (287.05 * (25.0 + 273.15))
        repIdealOk = verify_engineering_answer(
            "m_air = (p_g + p_atm) * V_tank / (R_air * (T_tank + 273.15))",
            {
                "m_air": VariableSpec("kg", mExpected),
                "p_g": VariableSpec("kPag", 500.0),
                "p_atm": VariableSpec("kPaa", 101.325),
                "V_tank": VariableSpec("L", 200.0),
                "R_air": VariableSpec("J/(kg*K)", 287.05),
                "T_tank": VariableSpec("degC", 25.0),
            },
            domain="fluid_systems",
        )
        self.assertEqual(repIdealOk.status, "VERIFIED", repIdealOk.explanation)


class TestFaradUnitAndHardC06Prefactors(unittest.TestCase):
    """Tasks 4 & 5: BIPM F = farad (degF / °F = Fahrenheit) and HARD-C06 exact integer prefactors."""

    def testUnitSymbolFIsFaradAndDegFIsFahrenheit(self) -> None:
        fSpec = parse_unit("F")
        self.assertFalse(fSpec.is_affine_temp)
        self.assertEqual(fSpec.dims, RationalDimVec.from_ints(-1, -2, 4, 0, 2, 0, 0))
        self.assertAlmostEqual(fSpec.si_scale, 1.0, places=12)
        self.assertAlmostEqual(convert_value(1e6, "uF", "F"), 1.0, places=12)

        degFSpec = parse_unit("degF")
        self.assertTrue(degFSpec.is_affine_temp)
        self.assertAlmostEqual(convert_value(68.0, "degF", "degC"), 20.0, places=6)
        self.assertAlmostEqual(convert_value(68.0, "°F", "degC"), 20.0, places=6)

        # RC capacitor energy using "F" directly now passes VERIFIED!
        repCap = verify_engineering_answer(
            "E_cap = 0.5 * C_cap * V_src^2",
            {
                "E_cap": VariableSpec("J", 0.5 * 1e-3 * 24.0 ** 2),
                "C_cap": VariableSpec("F", 1e-3),
                "V_src": VariableSpec("V", 24.0),
            },
            domain="electrical_circuits",
        )
        self.assertEqual(repCap.status, "VERIFIED", repCap.explanation)

    def testUnitSymbolCIsCoulombAndDegCIsCelsius(self) -> None:
        """P1-2 regression: BIPM SI symbol C is coulomb; Celsius is degC / °C only."""
        cSpec = parse_unit("C")
        self.assertFalse(cSpec.is_affine_temp)
        self.assertEqual(cSpec.dims, RationalDimVec.from_ints(0, 0, 1, 0, 1, 0, 0))
        self.assertAlmostEqual(cSpec.si_scale, 1.0, places=12)
        self.assertAlmostEqual(convert_value(1e6, "uC", "C"), 1.0, places=12)

        degCSpec = parse_unit("degC")
        self.assertTrue(degCSpec.is_affine_temp)
        self.assertAlmostEqual(convert_value(25.0, "degC", "K"), 298.15, places=6)
        self.assertAlmostEqual(convert_value(25.0, "°C", "K"), 298.15, places=6)

        repCharge = verify_engineering_answer(
            "q_c = I_a * t_s",
            {
                "q_c": VariableSpec("C", 12.0),
                "I_a": VariableSpec("A", 3.0),
                "t_s": VariableSpec("s", 4.0),
            },
            domain="electrical_circuits",
        )
        self.assertEqual(repCharge.status, "VERIFIED", repCharge.explanation)

    def testHardC06SimplySupportedJoistReturnsVerified(self) -> None:
        # Task 5: exact analytical integer prefactors 5 and 32 must verify when Stage 3 numeric passes
        delta = 5.0 * 2400.0 * 0.4 * (4.0 ** 4) / (32.0 * 1.0e10 * 0.05 * (0.2 ** 3))
        repJoist = verify_engineering_answer(
            "delta_max = 5 * q_floor * b_trib * L_span^4 / (32 * E_mod * b_sec * d_sec^3)",
            {
                "delta_max": VariableSpec("m", delta),
                "q_floor": VariableSpec("Pa", 2400.0),
                "b_trib": VariableSpec("m", 0.4),
                "L_span": VariableSpec("m", 4.0),
                "E_mod": VariableSpec("Pa", 1.0e10),
                "b_sec": VariableSpec("m", 0.05),
                "d_sec": VariableSpec("m", 0.2),
            },
            domain="mechanics_structures",
        )
        self.assertEqual(repJoist.status, "VERIFIED", repJoist.explanation)
        self.assertEqual(repJoist.checks["numerical"].status, "passed")
        self.assertEqual(repJoist.checks["physical_constraints"].status, "passed")



class TestNoValuePrefactorAttribution(unittest.TestCase):
    """Without values, kappa != 1 is accepted only when exactly explained by the equation's own literals."""

    @staticmethod
    def _status(eq: str, units: dict) -> tuple:
        rep = verify_engineering_answer(eq, {k: VariableSpec(u) for k, u in units.items()})
        return rep.status, rep.unverified_aspects

    def testPhysicalPrefactorsWithConversionsAreAccepted(self) -> None:
        cases = [
            ("I_line = P_pump * 1000 / (sqrt(3) * V_LL * pf)", {"I_line": "A", "P_pump": "kW", "V_LL": "V", "pf": "1"}, "1.73205^-1"),
            ("E_kJ = 0.5 * m * v^2 / 1000", {"E_kJ": "kJ", "m": "kg", "v": "m/s"}, "0.5"),
            ("delta_mm = 5 * q * L^4 / (384 * E * I) * 1000", {"delta_mm": "mm", "q": "N/m", "L": "m", "E": "Pa", "I": "m^4"}, "384^-1"),
            ("A_m2 = pi * (D_mm / 1000)^2 / 4", {"A_m2": "m^2", "D_mm": "mm"}, "4^-1"),
        ]
        for eq, units, named in cases:
            with self.subTest(eq=eq):
                status, aspects = self._status(eq, units)
                self.assertEqual(status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
                self.assertTrue(any("physical prefactor" in a and named in a for a in aspects), aspects)

    def testWrongOrMissingConversionsStayRejected(self) -> None:
        cases = [
            ("I_line = P_pump / (sqrt(3) * V_LL * pf)", {"I_line": "A", "P_pump": "kW", "V_LL": "V", "pf": "1"}),
            ("E_kJ = 0.5 * m * v^2", {"E_kJ": "kJ", "m": "kg", "v": "m/s"}),
            ("delta_mm = 5 * q * L^4 / (384 * E * I)", {"delta_mm": "mm", "q": "N/m", "L": "m", "E": "Pa", "I": "m^4"}),
            ("A_m2 = pi * (D_mm / 100)^2 / 4", {"A_m2": "m^2", "D_mm": "mm"}),
            ("P_w = (I_ma / 100)^2 * R", {"P_w": "W", "I_ma": "mA", "R": "Ohm"}),
            ("V_m3s = V_cfm * 0.0283168466", {"V_m3s": "m^3/s", "V_cfm": "cfm"}),
            ("L_in = L_ft * 3", {"L_in": "in", "L_ft": "ft"}),
            ("t_s = t_min * 2", {"t_s": "s", "t_min": "min"}),
            ("V_m3h = V_m3s * 60", {"V_m3h": "m^3/h", "V_m3s": "m^3/s"}),
        ]
        for eq, units in cases:
            with self.subTest(eq=eq):
                self.assertEqual(self._status(eq, units)[0], "ERROR_DETECTED")

    def testCombinedLiteralNeedsValues(self) -> None:
        units = {"I_line": "A", "P_kW": "kW", "V_LL": "V", "pf": "1"}
        self.assertEqual(self._status("I_line = P_kW * 577.35 / (V_LL * pf)", units)[0], "ERROR_DETECTED")
        rep = verify_engineering_answer(
            "I_line = P_kW * 577.35 / (V_LL * pf)",
            {"I_line": VariableSpec("A", 10.0 * 577.35 / (460.0 * 0.85)), "P_kW": VariableSpec("kW", 10.0),
             "V_LL": VariableSpec("V", 460.0), "pf": VariableSpec("1", 0.85)},
        )
        self.assertIn(rep.status, ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED"))

    def testCompoundFtUnitsNotHijackedByUcumFemtoTonne(self) -> None:
        """Regression for Known Limit 4: compound 'ft/min', 'ft/s', 'ft/s^2' must use core 'ft' ([L]),
        not UCUM whole-expression 'f' (femto) + 't' (metric tonne) = 1e-12 kg."""
        # Trigger lazy external resolver registration first
        verify_engineering_answer("x = y", {"x": VariableSpec("m"), "y": VariableSpec("m")})

        for u, expectedDims, expectedScale in [
            ("ft/min", RationalDimVec.from_ints(0, 1, -1, 0, 0, 0, 0), 0.3048 / 60.0),
            ("ft/s", RationalDimVec.from_ints(0, 1, -1, 0, 0, 0, 0), 0.3048),
            ("ft/s^2", RationalDimVec.from_ints(0, 1, -2, 0, 0, 0, 0), 0.3048),
        ]:
            with self.subTest(unit=u):
                spec = parse_unit(u)
                self.assertEqual(spec.dims, expectedDims)
                self.assertAlmostEqual(spec.si_scale, expectedScale, places=12)

        # Missing /0.3048 (m/min instead of ft/min) must fail unit-scale check, NOT "expected kg/s"
        repBad = verify_engineering_answer(
            "u_x = sqrt(2*a_y*h_z*0.3048)*60",
            {
                "u_x": VariableSpec("ft/min"),
                "a_y": VariableSpec("m/s^2"),
                "h_z": VariableSpec("ft"),
            },
        )
        self.assertEqual(repBad.status, "ERROR_DETECTED")
        self.assertTrue(any("Unit-scale mismatch" in e for e in repBad.detected_errors), repBad.detected_errors)
        self.assertFalse(
            any("kg/s" in e or "Dimensional mismatch" in e for e in repBad.detected_errors),
            repBad.detected_errors,
        )

        # Exact conversion to ft/min: accepted without values (2^(1/2) attributed as prefactor) and VERIFIED with values
        repGoodNoVal = verify_engineering_answer(
            "u_x = sqrt(2*a_y*h_z*0.3048)/0.3048*60",
            {
                "u_x": VariableSpec("ft/min"),
                "a_y": VariableSpec("m/s^2"),
                "h_z": VariableSpec("ft"),
            },
        )
        self.assertEqual(repGoodNoVal.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", repGoodNoVal.detected_errors)

        aVal, hVal = 9.81, 10.0
        uVal = math.sqrt(2.0 * aVal * hVal * 0.3048) / 0.3048 * 60.0
        repGoodVal = verify_engineering_answer(
            "u_x = sqrt(2*a_y*h_z*0.3048)/0.3048*60",
            {
                "u_x": VariableSpec("ft/min", uVal),
                "a_y": VariableSpec("m/s^2", aVal),
                "h_z": VariableSpec("ft", hVal),
            },
        )
        self.assertEqual(repGoodVal.status, "VERIFIED", repGoodVal.detected_errors)

        # Verify compound 'ft/min' beats an active external UCUM-like resolver (which reads 'ft' as femto-tonne),
        # while whole-expression fallback still resolves UCUM dot/bracket syntax ('kg.m/s2', '[Btu_IT]/h') offline.
        from orthog_physguard.units import UnitResolution, UnitSpec, _UNIT_RESOLVERS, resolve_unit

        def _offlineUcumLikeResolver(symbol: str, allow_online: bool = False):
            if symbol in ("ft/min", "ft/s"):
                return UnitResolution(
                    unit_spec=UnitSpec(symbol, RationalDimVec.from_ints(1, 0, -1, 0, 0, 0, 0), 1e-12),
                    source="ucum",
                    source_id=symbol,
                )
            if symbol == "kg.m/s2":
                return UnitResolution(
                    unit_spec=UnitSpec(symbol, RationalDimVec.from_ints(1, 1, -2, 0, 0, 0, 0), 1.0),
                    source="ucum",
                    source_id=symbol,
                )
            if symbol == "[Btu_IT]/h":
                return UnitResolution(
                    unit_spec=UnitSpec(symbol, RationalDimVec.from_ints(1, 2, -3, 0, 0, 0, 0), 1055.05585262 / 3600.0),
                    source="ucum",
                    source_id=symbol,
                )
            return None

        _UNIT_RESOLVERS.append(_offlineUcumLikeResolver)
        try:
            self.assertEqual(resolve_unit("ft/min").source, "compound_algebra")
            self.assertEqual(resolve_unit("ft/min").unit_spec.dims, RationalDimVec.from_ints(0, 1, -1, 0, 0, 0, 0))
            self.assertEqual(resolve_unit("kg.m/s2").unit_spec.dims, RationalDimVec.from_ints(1, 1, -2, 0, 0, 0, 0))
            self.assertEqual(resolve_unit("[Btu_IT]/h").unit_spec.dims, RationalDimVec.from_ints(1, 2, -3, 0, 0, 0, 0))
        finally:
            _UNIT_RESOLVERS.remove(_offlineUcumLikeResolver)


if __name__ == "__main__":
    unittest.main()
