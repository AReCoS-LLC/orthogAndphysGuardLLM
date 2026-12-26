# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for HVAC-R vapor-compression, airside, fan-affinity & electrical commissioning laws/units."""

from __future__ import annotations

import math
import unittest

from orthog_physguard import (
    ATOMIC_UNITS,
    GOVERNING_LAWS,
    VariableSpec,
    convert_value,
    verify_engineering_answer,
    verify_governing_law,
)


class TestHvacrUnitsAndCommissioningLaws(unittest.TestCase):
    def test_hvacr_and_electrical_units_exact_conversions(self) -> None:
        self.assertGreaterEqual(len(ATOMIC_UNITS), 113)
        # 12 MBH == 12000 BTUh == 1 RT (exact to machine precision)
        self.assertAlmostEqual(convert_value(12.0, "MBH", "RT"), 1.0, places=10)
        self.assertAlmostEqual(convert_value(12000.0, "BTUh", "RT"), 1.0, places=10)
        # Static pressure: 1 inWC == 249.08891 Pa, 1 mmH2O == 9.80665 Pa
        self.assertAlmostEqual(convert_value(1.0, "inWC", "Pa"), 249.08891, places=5)
        self.assertAlmostEqual(convert_value(1.0, "inH2O", "inWC"), 1.0, places=12)
        self.assertAlmostEqual(convert_value(100.0, "mmH2O", "Pa"), 980.665, places=5)
        # Airflow & apparent power & IAQ ppm
        self.assertAlmostEqual(convert_value(1000.0, "SCFM", "CFM"), 1000.0, places=12)
        self.assertAlmostEqual(convert_value(48.0, "kVA", "VA"), 48000.0, places=6)
        self.assertAlmostEqual(convert_value(800.0, "ppm", "1"), 8e-4, places=12)
        self.assertAlmostEqual(convert_value(500.0, "ppb", "ppm"), 0.5, places=12)

    def test_60_canonical_laws_registered(self) -> None:
        self.assertGreaterEqual(len(GOVERNING_LAWS), 60)

    def test_parallel_resistance_and_three_phase_power_laws(self) -> None:
        # RS-485 120 || 120 = 60 Ohm
        rep_r = verify_engineering_answer(
            "R_eq = (R1 * R2) / (R1 + R2)",
            {
                "R_eq": VariableSpec("Ohm", 60.0),
                "R1": VariableSpec("Ohm", 120.0),
                "R2": VariableSpec("Ohm", 120.0),
            },
            domain="electrical_circuits",
            governing_law="parallel_resistance_two",
        )
        self.assertEqual(rep_r.status, "VERIFIED")
        self.assertEqual(rep_r.checks["governing_law"].status, "passed")

        # Series formula submitted as parallel law MUST FAIL Stage 5
        bad_r = verify_governing_law("R_eq = R1 + R2", "parallel_resistance_two")
        self.assertEqual(bad_r.status, "failed")

        # Balanced 3-phase 480 V, 60 A, PF = 0.85 -> 42399.88 W (exact W = V * A scale)
        p_w = math.sqrt(3.0) * 480.0 * 60.0 * 0.85
        rep_3p = verify_engineering_answer(
            "P_3ph = sqrt(3) * V_ll * I_line * PF",
            {
                "P_3ph": VariableSpec("W", p_w),
                "V_ll": VariableSpec("V", 480.0),
                "I_line": VariableSpec("A", 60.0),
                "PF": VariableSpec("1", 0.85),
            },
            domain="electrical_circuits",
            governing_law="three_phase_real_power",
        )
        self.assertEqual(rep_3p.status, "VERIFIED")

        # Unit-scale trap: declaring P_3ph in kW without /1000 MUST be caught by Orthog-PhysGuard
        rep_3p_scale_bug = verify_engineering_answer(
            "P_3ph = sqrt(3) * V_ll * I_line * PF",
            {
                "P_3ph": VariableSpec("kW", p_w / 1000.0),
                "V_ll": VariableSpec("V", 480.0),
                "I_line": VariableSpec("A", 60.0),
                "PF": VariableSpec("1", 0.85),
            },
            domain="electrical_circuits",
            governing_law="three_phase_real_power",
        )
        self.assertEqual(rep_3p_scale_bug.status, "ERROR_DETECTED")

        # Missing sqrt(3) factor MUST FAIL Stage 5
        bad_3p = verify_governing_law("P_3ph = V_ll * I_line * PF", "three_phase_real_power")
        self.assertEqual(bad_3p.status, "failed")
        self.assertEqual(bad_3p.defect_type, "constant_factor")

    def test_hvacr_vapor_compression_superheat_subcooling_and_fan_affinity(self) -> None:
        # Vapor compression 1st Law: Q_cond = Q_evap + W_comp
        rep_vc = verify_engineering_answer(
            "Q_cond = Q_evap + W_comp",
            {
                "Q_cond": VariableSpec("kW", 14.0),
                "Q_evap": VariableSpec("kW", 10.5),
                "W_comp": VariableSpec("kW", 3.5),
            },
            domain="thermo_hvac",
            governing_law="vapor_compression_energy_balance",
        )
        self.assertEqual(rep_vc.status, "VERIFIED")

        # Superheat & subcooling sign inversion detection
        ok_sh = verify_governing_law("DeltaT_sh = T_suc - T_sat_evap", "evaporator_superheat")
        self.assertEqual(ok_sh.status, "passed")
        bad_sh = verify_governing_law("DeltaT_sh = T_sat_evap - T_suc", "evaporator_superheat")
        self.assertEqual(bad_sh.status, "failed")

        ok_sc = verify_governing_law("DeltaT_sc = T_sat_cond - T_liq", "condenser_subcooling")
        self.assertEqual(ok_sc.status, "passed")

        # Refrigeration capacity & compressor enthalpy work
        rep_q = verify_engineering_answer(
            "Q_evap = m_dot * (h_evap_out - h_evap_in)",
            {
                "Q_evap": VariableSpec("kW", 10.5),
                "m_dot": VariableSpec("kg/s", 0.06),
                "h_evap_out": VariableSpec("kJ/kg", 415.0),
                "h_evap_in": VariableSpec("kJ/kg", 240.0),
            },
            domain="thermo_hvac",
            governing_law="refrigeration_capacity_enthalpy",
        )
        self.assertEqual(rep_q.status, "VERIFIED")

        rep_w = verify_engineering_answer(
            "W_comp = m_dot * (h_dis - h_suc)",
            {
                "W_comp": VariableSpec("kW", 3.0),
                "m_dot": VariableSpec("kg/s", 0.06),
                "h_dis": VariableSpec("kJ/kg", 465.0),
                "h_suc": VariableSpec("kJ/kg", 415.0),
            },
            domain="thermo_hvac",
            governing_law="compressor_work_enthalpy",
        )
        self.assertEqual(rep_w.status, "VERIFIED")

        # Carnot heating COP
        ok_ch = verify_governing_law("COP_h_carnot = T_cond / (T_cond - T_evap)", "carnot_heating_cop")
        self.assertEqual(ok_ch.status, "passed")

        # Airside sensible cooling: 4000 CFM converted to m^3/s -> exact kW = kg/m^3 * m^3/s * kJ/(kg*K) * K
        v_m3s = convert_value(4000.0, "CFM", "m^3/s")
        q_kw = 1.2 * v_m3s * 1.005 * 8.0
        rep_air = verify_engineering_answer(
            "Q_sens = rho_air * V_dot * c_p_air * (T_ra - T_sa)",
            {
                "Q_sens": VariableSpec("kW", q_kw),
                "rho_air": VariableSpec("kg/m^3", 1.2),
                "V_dot": VariableSpec("m^3/s", v_m3s),
                "c_p_air": VariableSpec("kJ/(kg*K)", 1.005),
                "T_ra": VariableSpec("K", 295.15),
                "T_sa": VariableSpec("K", 287.15),
            },
            domain="thermo_hvac",
            governing_law="airside_sensible_cooling",
        )
        self.assertEqual(rep_air.status, "VERIFIED")

        # VFD Fan cubic affinity law (catches quadratic exponent bug!)
        rep_fan = verify_engineering_answer(
            "P_2 = P_1 * (N_2 / N_1)^3",
            {
                "P_2": VariableSpec("kW", 1.25),
                "P_1": VariableSpec("kW", 10.0),
                "N_2": VariableSpec("Hz", 30.0),
                "N_1": VariableSpec("Hz", 60.0),
            },
            domain="fluid_systems",
            governing_law="fan_affinity_power",
        )
        self.assertEqual(rep_fan.status, "VERIFIED")

        bad_fan = verify_governing_law("P_2 = P_1 * (N_2 / N_1)^2", "fan_affinity_power")
        self.assertEqual(bad_fan.status, "failed")


if __name__ == "__main__":
    unittest.main()
