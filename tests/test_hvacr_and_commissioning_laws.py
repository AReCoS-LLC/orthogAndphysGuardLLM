# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for HVAC-R vapor-compression, airside, fan-affinity & electrical commissioning laws/units."""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    ATOMIC_UNITS,
    EngineeringContext,
    EquipmentContext,
    GOVERNING_LAWS,
    HAS_COOLPROP,
    OrthogonalStructureStore,
    RoleSlotConstraint,
    StatePointSpec,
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

    def test_72_canonical_laws_registered_and_browser_catalog_in_sync(self) -> None:
        self.assertGreaterEqual(len(GOVERNING_LAWS), 72)
        expected_new = (
            "coil_room_sensible_balance",
            "zeotropic_dew_superheat",
            "zeotropic_bubble_subcooling",
            "zeotropic_temperature_glide",
            "gas_cooler_enthalpy_balance",
            "moist_air_enthalpy",
            "coil_total_energy_balance",
            "sensible_heat_ratio",
            "airside_latent_load",
            "two_phase_mixture_enthalpy",
            "compressor_volumetric_mass_flow",
            "expansion_valve_orifice_flow",
        )
        for law_id in expected_new:
            self.assertIn(law_id, GOVERNING_LAWS)

        # Ensure docs/index.html searchable browser catalog stays synchronized with GOVERNING_LAWS
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        m = re.search(r"const LAW_CATALOG_72 = \[(.*?)\];", html, flags=re.S)
        self.assertIsNotNone(m, "LAW_CATALOG_72 missing from docs/index.html")
        assert m is not None
        html_ids = set(re.findall(r'\["([a-z0-9_]+)",', m.group(1)))
        self.assertEqual(html_ids, set(GOVERNING_LAWS.keys()))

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

    def test_coil_room_sensible_balance_and_effective_vs_nominal_mass_flow_swap(self) -> None:
        # Coil-to-room First-Law sensible balance: Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)
        # Clifford Cl(N,0) MUST catch unfaulted/nominal m_dot_air_nom [kg/s] swapped for effective m_dot_air_eff [kg/s]
        # AND catch supply/room temperature sign inversion (T_room - T_sup) inside parentheses!
        store = OrthogonalStructureStore(payload_dim=8, seed=2027)
        store.bind("coil_air", "effective_mass_flow", "m_dot_air_eff", "kg/s", 0.42)
        store.bind("coil_air", "nominal_mass_flow", "m_dot_air_nom", "kg/s", 0.60)
        store.bind("air", "specific_heat", "c_p_air", "J/(kg*K)", 1006.0)
        store.bind("supply_air", "temperature", "T_sup", "K", 308.15)
        store.bind("room_air", "temperature", "T_room", "K", 294.15)
        store.bind("supply_stream", "sensible_heat", "Q_sup", "W", 0.42 * 1006.0 * 14.0)
        store.build_superposition()

        for rec in store.query_all():
            self.assertLess(rec.l2_error, 1e-12)

        slots = [
            RoleSlotConstraint("supply_stream", "sensible_heat", position="lhs"),
            RoleSlotConstraint("coil_air", "effective_mass_flow", position="paired_with", partner_role=("air", "specific_heat")),
            RoleSlotConstraint("supply_air", "temperature", position="positive_term"),
            RoleSlotConstraint("room_air", "temperature", position="negative_term"),
        ]

        q_eff = 0.42 * 1006.0 * (308.15 - 294.15)
        rep_ok = verify_engineering_answer(
            "Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)",
            {
                "Q_sup": VariableSpec("W", q_eff),
                "m_dot_air_eff": VariableSpec("kg/s", 0.42),
                "c_p_air": VariableSpec("J/(kg*K)", 1006.0),
                "T_sup": VariableSpec("K", 308.15),
                "T_room": VariableSpec("K", 294.15),
            },
            domain="thermo_hvac",
            governing_law="coil_room_sensible_balance",
            assumptions={"orthogonal_store": store},
            role_slot_constraints=slots,
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)
        self.assertEqual(rep_ok.checks["governing_law"].status, "passed")

        # Same-unit [kg/s] swap: m_dot_air_nom substituted for m_dot_air_eff even when Q_sup matches m_dot_air_nom!
        q_nom = 0.60 * 1006.0 * (308.15 - 294.15)
        rep_swap = verify_engineering_answer(
            "Q_sup = m_dot_air_nom * c_p_air * (T_sup - T_room)",
            {
                "Q_sup": VariableSpec("W", q_nom),
                "m_dot_air_nom": VariableSpec("kg/s", 0.60),
                "c_p_air": VariableSpec("J/(kg*K)", 1006.0),
                "T_sup": VariableSpec("K", 308.15),
                "T_room": VariableSpec("K", 294.15),
            },
            domain="thermo_hvac",
            assumptions={"orthogonal_store": store},
            role_slot_constraints=slots,
        )
        self.assertEqual(rep_swap.status, "ERROR_DETECTED")
        self.assertEqual(rep_swap.checks["dimensions"].status, "passed")
        self.assertEqual(rep_swap.checks["physical_constraints"].status, "failed")
        self.assertIn("term-pairing", rep_swap.explanation.lower())

        # Sign-polarity swap inside parentheses: (T_room - T_sup) caught by BOTH Cl(N,0) AST AND Stage 5!
        rep_sign = verify_engineering_answer(
            "Q_sup = m_dot_air_eff * c_p_air * (T_room - T_sup)",
            {
                "Q_sup": VariableSpec("W", -q_eff),
                "m_dot_air_eff": VariableSpec("kg/s", 0.42),
                "c_p_air": VariableSpec("J/(kg*K)", 1006.0),
                "T_sup": VariableSpec("K", 308.15),
                "T_room": VariableSpec("K", 294.15),
            },
            domain="thermo_hvac",
            governing_law="coil_room_sensible_balance",
            assumptions={"orthogonal_store": store},
            role_slot_constraints=slots,
        )
        self.assertEqual(rep_sign.status, "ERROR_DETECTED")
        self.assertEqual(rep_sign.checks["governing_law"].status, "failed")
        self.assertIn("sign-polarity", rep_sign.explanation.lower())

        # Valid algebraic rearrangement passes Stage 5
        rearr = verify_governing_law(
            "T_sup = T_room + Q_sup / (m_dot_air_eff * c_p_air)",
            "coil_room_sensible_balance",
        )
        self.assertEqual(rearr.status, "passed")

    def test_zeotropic_dew_superheat_bubble_subcooling_and_glide_guards(self) -> None:
        # Zeotropic blend (e.g., R-448A / R-407C): T_dew = 278.0 K, T_bubble = 272.5 K (5.5 K glide), T_suc = 284.0 K
        store = OrthogonalStructureStore(payload_dim=8, seed=2028)
        store.bind("suction", "vapor_temp", "T_suc", "K", 284.0)
        store.bind("evap_sat", "dew_temp", "T_dew", "K", 278.0)
        store.bind("evap_sat", "bubble_temp", "T_bubble", "K", 272.5)
        store.bind("suction", "superheat", "DeltaT_sh", "K", 6.0)
        store.build_superposition()

        sh_slots = [
            RoleSlotConstraint("suction", "superheat", position="lhs"),
            RoleSlotConstraint("suction", "vapor_temp", position="positive_term"),
            RoleSlotConstraint("evap_sat", "dew_temp", position="negative_term"),
        ]

        # 1. Valid dew-point superheat passes (including saturated vapor DeltaT_sh = 0 K without false 3rd-Law error!)
        rep_ok = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {
                "DeltaT_sh": VariableSpec("K", 6.0),
                "T_suc": VariableSpec("K", 284.0),
                "T_dew": VariableSpec("K", 278.0),
                "T_bubble": VariableSpec("K", 272.5),
            },
            domain="thermo_hvac",
            governing_law="zeotropic_dew_superheat",
            assumptions={"orthogonal_store": store},
            role_slot_constraints=sh_slots,
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        rep_sat_zero = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {
                "DeltaT_sh": VariableSpec("K", 0.0),
                "T_suc": VariableSpec("K", 278.0),
                "T_dew": VariableSpec("K", 278.0),
            },
            domain="thermo_hvac",
            governing_law="zeotropic_dew_superheat",
        )
        self.assertEqual(rep_sat_zero.status, "VERIFIED", rep_sat_zero.explanation)

        # 2. Same-unit [K] bubble-vs-dew swap: DeltaT_sh = T_suc - T_bubble (double-counts 5.5 K glide!)
        rep_bub_swap = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_bubble",
            {
                "DeltaT_sh": VariableSpec("K", 11.5),
                "T_suc": VariableSpec("K", 284.0),
                "T_bubble": VariableSpec("K", 272.5),
            },
            domain="thermo_hvac",
            governing_law="zeotropic_dew_superheat",
            assumptions={"orthogonal_store": store},
            role_slot_constraints=sh_slots,
        )
        self.assertEqual(rep_bub_swap.status, "ERROR_DETECTED")
        self.assertEqual(rep_bub_swap.checks["dimensions"].status, "passed")
        self.assertEqual(rep_bub_swap.checks["governing_law"].status, "failed")
        self.assertEqual(rep_bub_swap.checks["physical_constraints"].status, "failed")

        # 3. Inverted saturation ordering T_dew < T_bubble violates Gibbs phase equilibrium!
        rep_inv_sat = verify_engineering_answer(
            "DeltaT_glide = T_dew - T_bubble",
            {
                "DeltaT_glide": VariableSpec("K", -5.5),
                "T_dew": VariableSpec("K", 272.5),
                "T_bubble": VariableSpec("K", 278.0),
            },
            domain="thermo_hvac",
            governing_law="zeotropic_temperature_glide",
        )
        self.assertEqual(rep_inv_sat.status, "ERROR_DETECTED")
        self.assertIn("phase-equilibrium", rep_inv_sat.explanation.lower())

        # 4. Valid bubble-point subcooling & sign-inversion detection
        rep_sc = verify_engineering_answer(
            "DeltaT_sc = T_bubble - T_liq",
            {
                "DeltaT_sc": VariableSpec("K", 5.0),
                "T_bubble": VariableSpec("K", 312.0),
                "T_liq": VariableSpec("K", 307.0),
            },
            domain="thermo_hvac",
            governing_law="zeotropic_bubble_subcooling",
        )
        self.assertEqual(rep_sc.status, "VERIFIED", rep_sc.explanation)
        bad_sc = verify_governing_law("DeltaT_sc = T_liq - T_bubble", "zeotropic_bubble_subcooling")
        self.assertEqual(bad_sc.status, "failed")
        self.assertEqual(bad_sc.defect_type, "sign_inversion")

        bad_glide = verify_governing_law("DeltaT_glide = T_bubble - T_dew", "zeotropic_temperature_glide")
        self.assertEqual(bad_glide.status, "failed")
        self.assertEqual(bad_glide.defect_type, "sign_inversion")

    def test_supercritical_gas_cooler_and_pcrit_regime_guards(self) -> None:
        # Transcritical CO2 (R-744): P_crit = 73.773 bar, P_gc = 95 bar (supercritical)
        store = OrthogonalStructureStore(payload_dim=8, seed=2029)
        store.bind("gas_cooler", "heat_rejection", "Q_gc", "kW", 12.0)
        store.bind("gas_cooler", "mass_flow", "m_dot_r", "kg/s", 0.08)
        store.bind("gas_cooler", "inlet_enthalpy", "h_in", "kJ/kg", 480.0)
        store.bind("gas_cooler", "outlet_enthalpy", "h_out", "kJ/kg", 330.0)
        store.build_superposition()

        gc_slots = [
            RoleSlotConstraint("gas_cooler", "heat_rejection", position="lhs"),
            RoleSlotConstraint("gas_cooler", "mass_flow", position="paired_with", partner_role=("gas_cooler", "inlet_enthalpy")),
            RoleSlotConstraint("gas_cooler", "inlet_enthalpy", position="positive_term"),
            RoleSlotConstraint("gas_cooler", "outlet_enthalpy", position="negative_term"),
        ]

        # 1. Valid supercritical gas-cooler enthalpy balance passes
        rep_ok = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            governing_law="gas_cooler_enthalpy_balance",
            assumptions={"supercritical": True, "orthogonal_store": store},
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
            role_slot_constraints=gc_slots,
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        # 2. Swapped (h_out - h_in) caught by Cl(N,0) AST AND Stage 5
        rep_hswap = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_out - h_in)",
            {
                "Q_gc": VariableSpec("kW", -12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            governing_law="gas_cooler_enthalpy_balance",
            assumptions={"supercritical": True, "orthogonal_store": store},
            role_slot_constraints=gc_slots,
        )
        self.assertEqual(rep_hswap.status, "ERROR_DETECTED")
        self.assertEqual(rep_hswap.checks["governing_law"].status, "failed")

        # 3. Subcritical pressure P_gc <= P_crit under supercritical=True MUST FAIL!
        rep_subcrit = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 60.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"supercritical": True},
        )
        self.assertEqual(rep_subcrit.status, "ERROR_DETECTED")
        self.assertIn("supercritical pressure-regime", rep_subcrit.explanation.lower())

        # 4. Invoking condenser subcooling T_sat_cond at supercritical P_cond >= P_crit MUST FAIL!
        rep_bad_sc = verify_engineering_answer(
            "DeltaT_sc = T_sat_cond - T_liq",
            {
                "DeltaT_sc": VariableSpec("K", 5.0),
                "T_sat_cond": VariableSpec("K", 310.0),
                "T_liq": VariableSpec("K", 305.0),
                "P_cond": VariableSpec("bar", 95.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(rep_bad_sc.status, "ERROR_DETECTED")
        self.assertIn("supercritical phase-boundary", rep_bad_sc.explanation.lower())

        # 5. P0-2 regressions:
        # (a) transcritical=True with supercritical evaporator P_evap >= P_crit MUST FAIL!
        rep_tc_bad_evap = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_sat_evap",
            {
                "DeltaT_sh": VariableSpec("K", 6.0),
                "T_suc": VariableSpec("K", 290.0),
                "T_sat_evap": VariableSpec("K", 284.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_evap": VariableSpec("bar", 80.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"transcritical": True},
        )
        self.assertEqual(rep_tc_bad_evap.status, "ERROR_DETECTED")
        self.assertIn("evaporator", rep_tc_bad_evap.explanation.lower())

        # (b) supercritical=True with generic P <= P_crit MUST FAIL!
        rep_sup_gen_p = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P": VariableSpec("bar", 60.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"supercritical": True},
        )
        self.assertEqual(rep_sup_gen_p.status, "ERROR_DETECTED")
        self.assertIn("supercritical pressure-regime", rep_sup_gen_p.explanation.lower())

        # (c) Zeotropic condenser glide T_dew_cond / T_bubble_cond at supercritical P_cond >= P_crit MUST FAIL!
        rep_sup_glide = verify_engineering_answer(
            "DeltaT_glide = T_dew_cond - T_bubble_cond",
            {
                "DeltaT_glide": VariableSpec("K", 4.0),
                "T_dew_cond": VariableSpec("K", 314.0),
                "T_bubble_cond": VariableSpec("K", 310.0),
                "P_cond": VariableSpec("bar", 95.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(rep_sup_glide.status, "ERROR_DETECTED")
        self.assertIn("supercritical phase-boundary", rep_sup_glide.explanation.lower())

        # (d) equipment_type="gas_cooler" with explicit assumptions={"supercritical": False}
        #     allows legitimate winter subcritical CO2 condensing operation!
        rep_winter_subcrit = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 60.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"supercritical": False},
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
        )
        self.assertEqual(rep_winter_subcrit.status, "VERIFIED", rep_winter_subcrit.explanation)

        # (e) Round-2 P0-1 regressions: gas_cooler + transcritical=True must check subcritical P_evap < P_crit
        #     AND permit valid subcritical evaporator superheat while rejecting supercritical P_evap >= P_crit
        rep_gc_tc_bad_evap = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_evap": VariableSpec("bar", 80.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"transcritical": True},
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
        )
        self.assertEqual(rep_gc_tc_bad_evap.status, "ERROR_DETECTED")
        self.assertIn("evaporator", rep_gc_tc_bad_evap.explanation.lower())

        rep_gc_tc_ok_evap = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_sat_evap",
            {
                "DeltaT_sh": VariableSpec("K", 6.0),
                "T_suc": VariableSpec("K", 279.0),
                "T_sat_evap": VariableSpec("K", 273.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_evap": VariableSpec("bar", 35.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"transcritical": True},
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
        )
        self.assertEqual(rep_gc_tc_ok_evap.status, "VERIFIED", rep_gc_tc_ok_evap.explanation)

        rep_both_bad_evap = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("kW", 12.0),
                "m_dot_r": VariableSpec("kg/s", 0.08),
                "h_in": VariableSpec("kJ/kg", 480.0),
                "h_out": VariableSpec("kJ/kg", 330.0),
                "P_gc": VariableSpec("bar", 95.0),
                "P_evap": VariableSpec("bar", 80.0),
                "P_crit": VariableSpec("bar", 73.773),
            },
            domain="thermo_hvac",
            assumptions={"supercritical": True, "transcritical": True},
        )
        self.assertEqual(rep_both_bad_evap.status, "ERROR_DETECTED")
        self.assertIn("evaporator", rep_both_bad_evap.explanation.lower())

    def test_moist_air_enthalpy_sensible_latent_shr_and_orifice_laws(self) -> None:
        # 1. Psychrometric moist-air enthalpy: h_ma = c_p_a * T + W * (h_fg0 + c_p_v * T)
        # At T = 25 dC above 0 degC datum, W = 0.010 kg/kg -> h_ma = 1.006*25 + 0.010*(2501 + 1.86*25) = 50.625 kJ/kg
        h_ma_val = 1.006 * 25.0 + 0.010 * (2501.0 + 1.86 * 25.0)
        ma_store = OrthogonalStructureStore(payload_dim=8, seed=2030)
        ma_store.bind("dry_air", "specific_heat", "c_p_a", "kJ/(kg*K)", 1006.0)
        ma_store.bind("water_vapor", "specific_heat", "c_p_v", "kJ/(kg*K)", 1860.0)
        ma_store.bind("moist_air", "humidity_ratio", "W", "1", 0.010)
        ma_store.bind("moist_air", "enthalpy", "h_ma", "kJ/kg", h_ma_val * 1000.0)
        ma_store.build_superposition()

        ma_slots = [
            RoleSlotConstraint("moist_air", "enthalpy", position="lhs"),
            RoleSlotConstraint("water_vapor", "specific_heat", position="paired_with", partner_role=("moist_air", "humidity_ratio")),
        ]
        rep_ma = verify_engineering_answer(
            "h_ma = c_p_a * T + W * (h_fg0 + c_p_v * T)",
            {
                "h_ma": VariableSpec("kJ/kg", h_ma_val),
                "c_p_a": VariableSpec("kJ/(kg*K)", 1.006),
                "T": VariableSpec("dC", 25.0),
                "W": VariableSpec("1", 0.010),
                "h_fg0": VariableSpec("kJ/kg", 2501.0),
                "c_p_v": VariableSpec("kJ/(kg*K)", 1.86),
            },
            domain="thermo_hvac",
            governing_law="moist_air_enthalpy",
            assumptions={"orthogonal_store": ma_store},
            role_slot_constraints=ma_slots,
        )
        self.assertEqual(rep_ma.status, "VERIFIED", rep_ma.explanation)

        # Datum-explicit alternate form accepts affine degC temperatures cleanly!
        rep_ma_datum = verify_engineering_answer(
            "h_ma = c_p_a * (T_db - T_0) + W * (h_fg0 + c_p_v * (T_db - T_0))",
            {
                "h_ma": VariableSpec("kJ/kg", h_ma_val),
                "c_p_a": VariableSpec("kJ/(kg*K)", 1.006),
                "T_db": VariableSpec("degC", 25.0),
                "T_0": VariableSpec("degC", 0.0),
                "W": VariableSpec("1", 0.010),
                "h_fg0": VariableSpec("kJ/kg", 2501.0),
                "c_p_v": VariableSpec("kJ/(kg*K)", 1.86),
            },
            domain="thermo_hvac",
            governing_law="moist_air_enthalpy",
        )
        self.assertEqual(rep_ma_datum.status, "VERIFIED", rep_ma_datum.explanation)

        # Same-unit [kJ/(kg*K)] swap c_p_a <-> c_p_v caught by BOTH Cl(N,0) AST AND Stage 5!
        h_ma_swapped = 1.86 * 25.0 + 0.010 * (2501.0 + 1.006 * 25.0)
        rep_ma_swap = verify_engineering_answer(
            "h_ma = c_p_v * T + W * (h_fg0 + c_p_a * T)",
            {
                "h_ma": VariableSpec("kJ/kg", h_ma_swapped),
                "c_p_a": VariableSpec("kJ/(kg*K)", 1.006),
                "T": VariableSpec("dC", 25.0),
                "W": VariableSpec("1", 0.010),
                "h_fg0": VariableSpec("kJ/kg", 2501.0),
                "c_p_v": VariableSpec("kJ/(kg*K)", 1.86),
            },
            domain="thermo_hvac",
            governing_law="moist_air_enthalpy",
            assumptions={"orthogonal_store": ma_store},
            role_slot_constraints=ma_slots,
        )
        self.assertEqual(rep_ma_swap.status, "ERROR_DETECTED")
        self.assertEqual(rep_ma_swap.checks["governing_law"].status, "failed")
        self.assertEqual(rep_ma_swap.checks["physical_constraints"].status, "failed")

        # Missing vapor sensible term W * c_p_v * T caught as missing_term with zero numbers!
        bad_ma = verify_governing_law("h_ma = c_p_a * T + W * h_fg0", "moist_air_enthalpy")
        self.assertEqual(bad_ma.status, "failed")
        self.assertEqual(bad_ma.defect_type, "missing_term")

        # Negative humidity ratio violates mass conservation!
        rep_neg_w = verify_engineering_answer(
            "h_ma = c_p_a * T + W * (h_fg0 + c_p_v * T)",
            {
                "h_ma": VariableSpec("kJ/kg", 20.0),
                "c_p_a": VariableSpec("kJ/(kg*K)", 1.006),
                "T": VariableSpec("dC", 25.0),
                "W": VariableSpec("1", -0.002),
                "h_fg0": VariableSpec("kJ/kg", 2501.0),
                "c_p_v": VariableSpec("kJ/(kg*K)", 1.86),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(rep_neg_w.status, "ERROR_DETECTED")
        self.assertIn("humidity ratio", rep_neg_w.explanation.lower())

        # 2. Coil total energy balance & SHR: catches Q_sens <-> Q_lat [W] swap in numerator!
        coil_store = OrthogonalStructureStore(payload_dim=8, seed=2031)
        coil_store.bind("coil", "sensible_heat", "Q_sens", "W", 9000.0)
        coil_store.bind("coil", "latent_heat", "Q_lat", "W", 3000.0)
        coil_store.bind("coil", "total_heat", "Q_total", "W", 12000.0)
        coil_store.bind("coil", "shr", "SHR", "1", 0.75)
        coil_store.build_superposition()

        shr_slots = [
            RoleSlotConstraint("coil", "shr", position="lhs"),
            RoleSlotConstraint("coil", "sensible_heat", position="numerator"),
            RoleSlotConstraint("coil", "latent_heat", position="denominator"),
        ]
        rep_shr_ok = verify_engineering_answer(
            "SHR = Q_sens / (Q_sens + Q_lat)",
            {
                "SHR": VariableSpec("1", 0.75),
                "Q_sens": VariableSpec("W", 9000.0),
                "Q_lat": VariableSpec("W", 3000.0),
                "Q_total": VariableSpec("W", 12000.0),
            },
            domain="thermo_hvac",
            governing_law="sensible_heat_ratio",
            assumptions={"orthogonal_store": coil_store},
            role_slot_constraints=shr_slots,
        )
        self.assertEqual(rep_shr_ok.status, "VERIFIED", rep_shr_ok.explanation)

        # Swapped Q_lat in numerator (Latent Heat Ratio!) caught by BOTH Cl(N,0) AST AND Stage 5!
        rep_shr_swap = verify_engineering_answer(
            "SHR = Q_lat / (Q_sens + Q_lat)",
            {
                "SHR": VariableSpec("1", 0.25),
                "Q_sens": VariableSpec("W", 9000.0),
                "Q_lat": VariableSpec("W", 3000.0),
            },
            domain="thermo_hvac",
            governing_law="sensible_heat_ratio",
            assumptions={"orthogonal_store": coil_store},
            role_slot_constraints=shr_slots,
        )
        self.assertEqual(rep_shr_swap.status, "ERROR_DETECTED")
        self.assertEqual(rep_shr_swap.checks["governing_law"].status, "failed")
        self.assertEqual(rep_shr_swap.checks["physical_constraints"].status, "failed")

        # Alternate SHR = Q_sens / Q_total passes Stage 5 & 1st-Law coil balance catches mismatch
        self.assertEqual(verify_governing_law("SHR = Q_sens / Q_total", "sensible_heat_ratio").status, "passed")
        rep_tot_ok = verify_engineering_answer(
            "Q_total = Q_sens + Q_lat",
            {"Q_total": VariableSpec("W", 12000.0), "Q_sens": VariableSpec("W", 9000.0), "Q_lat": VariableSpec("W", 3000.0)},
            domain="thermo_hvac",
            governing_law="coil_total_energy_balance",
        )
        self.assertEqual(rep_tot_ok.status, "VERIFIED")
        rep_tot_bad = verify_engineering_answer(
            "Q_total = Q_sens + Q_lat",
            {"Q_total": VariableSpec("W", 14000.0), "Q_sens": VariableSpec("W", 9000.0), "Q_lat": VariableSpec("W", 3000.0)},
            domain="thermo_hvac",
            governing_law="coil_total_energy_balance",
        )
        self.assertEqual(rep_tot_bad.status, "ERROR_DETECTED")

        # 3. Airside latent load, two-phase mixture enthalpy, volumetric compressor flow & orifice valve flow
        q_lat_val = 0.8 * 2501000.0 * (0.014 - 0.009)
        rep_lat = verify_engineering_answer(
            "Q_lat = m_dot_da * h_fg * (W_in - W_out)",
            {
                "Q_lat": VariableSpec("W", q_lat_val),
                "m_dot_da": VariableSpec("kg/s", 0.8),
                "h_fg": VariableSpec("J/kg", 2501000.0),
                "W_in": VariableSpec("1", 0.014),
                "W_out": VariableSpec("1", 0.009),
            },
            domain="thermo_hvac",
            governing_law="airside_latent_load",
        )
        self.assertEqual(rep_lat.status, "VERIFIED", rep_lat.explanation)
        self.assertEqual(
            verify_governing_law("Q_lat = m_dot_da * h_fg * (W_out - W_in)", "airside_latent_load").defect_type,
            "sign_inversion",
        )

        # Two-phase mixture enthalpy: equivalent convex form passes; out-of-range quality x_q > 1 fails!
        self.assertEqual(
            verify_governing_law("h_mix = (1 - x_q) * h_f + x_q * h_g", "two_phase_mixture_enthalpy").status,
            "passed",
        )
        self.assertEqual(
            verify_governing_law("x_q = (h_mix - h_f) / (h_g - h_f)", "two_phase_mixture_enthalpy").status,
            "passed",
        )
        rep_tp_bad_x = verify_engineering_answer(
            "h_mix = h_f + x_q * (h_g - h_f)",
            {
                "h_mix": VariableSpec("kJ/kg", 450.0),
                "h_f": VariableSpec("kJ/kg", 200.0),
                "h_g": VariableSpec("kJ/kg", 400.0),
                "x_q": VariableSpec("1", 1.25),
            },
            domain="thermo_hvac",
            governing_law="two_phase_mixture_enthalpy",
        )
        self.assertEqual(rep_tp_bad_x.status, "ERROR_DETECTED")

        # Positive-displacement compressor mass flow
        m_comp = 0.85 * 22.0 * 3.5e-5 * 60.0
        rep_mcomp = verify_engineering_answer(
            "m_dot_r = eta_vol * rho_suc * V_disp * N_comp",
            {
                "m_dot_r": VariableSpec("kg/s", m_comp),
                "eta_vol": VariableSpec("1", 0.85),
                "rho_suc": VariableSpec("kg/m^3", 22.0),
                "V_disp": VariableSpec("m^3", 3.5e-5),
                "N_comp": VariableSpec("Hz", 60.0),
            },
            domain="thermo_hvac",
            governing_law="compressor_volumetric_mass_flow",
        )
        self.assertEqual(rep_mcomp.status, "VERIFIED", rep_mcomp.explanation)

        # Expansion-valve orifice flow: catches missing sqrt(2) constant factor!
        m_orf = 0.65 * 2.0e-6 * math.sqrt(2.0 * 1150.0 * 800e3)
        rep_orf = verify_engineering_answer(
            "m_dot = C_d * A_orf * sqrt(2 * rho * dP)",
            {
                "m_dot": VariableSpec("kg/s", m_orf),
                "C_d": VariableSpec("1", 0.65),
                "A_orf": VariableSpec("m^2", 2.0e-6),
                "rho": VariableSpec("kg/m^3", 1150.0),
                "dP": VariableSpec("Pa", 800e3),
            },
            domain="fluid_systems",
            governing_law="expansion_valve_orifice_flow",
        )
        self.assertEqual(rep_orf.status, "VERIFIED", rep_orf.explanation)
        bad_orf = verify_governing_law("m_dot = C_d * A_orf * sqrt(rho * dP)", "expansion_valve_orifice_flow")
        self.assertEqual(bad_orf.status, "failed")
        self.assertEqual(bad_orf.defect_type, "constant_factor")

    @unittest.skipUnless(HAS_COOLPROP, "CoolProp not installed")
    def test_coolprop_zeotropic_dew_vs_bubble_and_supercritical_co2(self) -> None:
        from CoolProp.CoolProp import PropsSI

        # 1. Zeotropic blend R407C at 600 kPa: T_dew > T_bubble by ~6 K
        p_evap = 600e3
        t_bub = float(PropsSI("T", "P", p_evap, "Q", 0.0, "R407C"))
        t_dew = float(PropsSI("T", "P", p_evap, "Q", 1.0, "R407C"))
        self.assertGreater(t_dew - t_bub, 4.0)
        t_suc = t_dew + 6.0

        ctx_zeo = EngineeringContext(
            equipment=EquipmentContext(equipment_type="evaporator", refrigerant="R407C"),
            state_points={
                "suction": StatePointSpec(
                    "suction", "R407C", P=p_evap, T=t_suc,
                    reported_T_dew=t_dew, reported_T_bubble=t_bub,
                ),
            },
        )
        rep_zeo_ok = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {
                "DeltaT_sh": VariableSpec("K", 6.0),
                "T_suc": VariableSpec("K", t_suc),
                "T_dew": VariableSpec("K", t_dew),
                "T_bubble": VariableSpec("K", t_bub),
            },
            context=ctx_zeo,
            governing_law="zeotropic_dew_superheat",
        )
        self.assertEqual(rep_zeo_ok.status, "VERIFIED", rep_zeo_ok.explanation)
        self.assertGreater(rep_zeo_ok.coolprop_properties["suction"]["glide_K"], 4.0)

        # Reporting T_bubble as T_dew MUST be caught by CoolProp!
        ctx_zeo_bad = EngineeringContext(
            equipment=EquipmentContext(equipment_type="evaporator", refrigerant="R407C"),
            state_points={
                "suction": StatePointSpec("suction", "R407C", P=p_evap, T=t_suc, reported_T_dew=t_bub),
            },
        )
        rep_zeo_bad = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {"DeltaT_sh": VariableSpec("K", t_suc - t_bub), "T_suc": VariableSpec("K", t_suc), "T_dew": VariableSpec("K", t_bub)},
            context=ctx_zeo_bad,
        )
        self.assertEqual(rep_zeo_bad.status, "ERROR_DETECTED")
        self.assertIn("T_dew", rep_zeo_bad.explanation)

        # 2. Supercritical CO2 gas cooler at 95 bar (> P_crit = 73.773 bar)
        p_gc = 95e5
        h_in = float(PropsSI("H", "P", p_gc, "T", 380.0, "CO2"))
        h_out = float(PropsSI("H", "P", p_gc, "T", 310.0, "CO2"))
        m_dot = 0.08
        ctx_co2 = EngineeringContext(
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
            state_points={
                "gc_in": StatePointSpec("gc_in", "CO2", P=p_gc, T=380.0, reported_h=h_in),
                "gc_out": StatePointSpec("gc_out", "CO2", P=p_gc, T=310.0, reported_h=h_out),
            },
        )
        rep_co2 = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2,
            governing_law="gas_cooler_enthalpy_balance",
        )
        self.assertEqual(rep_co2.status, "VERIFIED", rep_co2.explanation)
        self.assertEqual(rep_co2.coolprop_properties["gc_in"]["is_supercritical"], 1.0)

        # Asking CoolProp to verify T_sat at supercritical CO2 pressure MUST fail explicitly!
        ctx_co2_sat = EngineeringContext(
            equipment=EquipmentContext(equipment_type="gas_cooler", refrigerant="CO2"),
            state_points={
                "gc_out": StatePointSpec("gc_out", "CO2", P=p_gc, T=310.0, reported_T_sat=304.0),
            },
        )
        rep_co2_sat = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2_sat,
        )
        self.assertEqual(rep_co2_sat.status, "ERROR_DETECTED")
        self.assertIn("supercritical", rep_co2_sat.explanation.lower())

        # 3. P0-1 regression: (T, Q) state point WITHOUT explicit P must compute P(T, Q) and verify T_dew/T_bubble!
        ctx_tq_ok = EngineeringContext(
            equipment=EquipmentContext(equipment_type="evaporator", refrigerant="R407C"),
            state_points={
                "evap_dew": StatePointSpec("evap_dew", "R407C", T=t_dew, Q=1.0, reported_T_dew=t_dew, reported_T_bubble=t_bub),
            },
        )
        rep_tq_ok = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {"DeltaT_sh": VariableSpec("K", 6.0), "T_suc": VariableSpec("K", t_suc), "T_dew": VariableSpec("K", t_dew)},
            context=ctx_tq_ok,
        )
        self.assertEqual(rep_tq_ok.status, "VERIFIED", rep_tq_ok.explanation)
        self.assertIn("P_Pa", rep_tq_ok.coolprop_properties["evap_dew"])

        ctx_tq_bad = EngineeringContext(
            equipment=EquipmentContext(equipment_type="evaporator", refrigerant="R407C"),
            state_points={
                "evap_dew": StatePointSpec("evap_dew", "R407C", T=t_dew, Q=1.0, reported_T_dew=999.0),
            },
        )
        rep_tq_bad = verify_engineering_answer(
            "DeltaT_sh = T_suc - T_dew",
            {"DeltaT_sh": VariableSpec("K", 6.0), "T_suc": VariableSpec("K", t_suc), "T_dew": VariableSpec("K", t_dew)},
            context=ctx_tq_bad,
        )
        self.assertEqual(rep_tq_bad.status, "ERROR_DETECTED")
        self.assertIn("T_dew", rep_tq_bad.explanation)

        # 4. P2-1 regression: sub-triple-point CO2 (1 bar < P_triple = 5.18 bar) refuses liquid-vapor T_sat!
        ctx_co2_subtriple = EngineeringContext(
            equipment=EquipmentContext(equipment_type="general", refrigerant="CO2"),
            state_points={
                "low_p": StatePointSpec("low_p", "CO2", P=1.0e5, T=250.0, reported_T_sat=184.9),
            },
        )
        rep_subtriple = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2_subtriple,
        )
        self.assertEqual(rep_subtriple.status, "ERROR_DETECTED")
        self.assertIn("triple", rep_subtriple.explanation.lower())

        # 5. Round-2 P0-2 regressions: sub-triple-point CO2 liquid-vapor quality Q states MUST fail
        #    and MUST NOT certify extrapolated metastable enthalpy in satisfied_constraints!
        h_meta_p = float(PropsSI("H", "P", 1.0e5, "Q", 0.5, "CO2"))
        ctx_co2_pq_sub = EngineeringContext(
            equipment=EquipmentContext(equipment_type="general", refrigerant="CO2"),
            state_points={
                "evap": StatePointSpec("evap", "CO2", P=1.0e5, Q=0.5, reported_h=h_meta_p),
            },
        )
        rep_pq_sub = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2_pq_sub,
        )
        self.assertEqual(rep_pq_sub.status, "ERROR_DETECTED")
        self.assertIn("triple", rep_pq_sub.explanation.lower())
        self.assertFalse(any("CoolProp verified evap.h" in s for s in rep_pq_sub.satisfied_constraints))

        h_meta_t = float(PropsSI("H", "T", 200.0, "Q", 0.0, "CO2"))
        ctx_co2_tq_sub = EngineeringContext(
            equipment=EquipmentContext(equipment_type="general", refrigerant="CO2"),
            state_points={
                "evap": StatePointSpec("evap", "CO2", T=200.0, Q=0.0, reported_h=h_meta_t),
            },
        )
        rep_tq_sub = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2_tq_sub,
        )
        self.assertEqual(rep_tq_sub.status, "ERROR_DETECTED")
        self.assertIn("triple", rep_tq_sub.explanation.lower())
        self.assertFalse(any("CoolProp verified evap.h" in s for s in rep_tq_sub.satisfied_constraints))

        # Valid single-phase CO2 vapor below P_triple (P=1 bar, T=250 K, Q=None) MUST still pass VERIFIED!
        h_gas_1bar = float(PropsSI("H", "P", 1.0e5, "T", 250.0, "CO2"))
        ctx_co2_gas = EngineeringContext(
            equipment=EquipmentContext(equipment_type="general", refrigerant="CO2"),
            state_points={
                "gas": StatePointSpec("gas", "CO2", P=1.0e5, T=250.0, reported_h=h_gas_1bar),
            },
        )
        rep_gas_ok = verify_engineering_answer(
            "Q_gc = m_dot_r * (h_in - h_out)",
            {
                "Q_gc": VariableSpec("W", m_dot * (h_in - h_out)),
                "m_dot_r": VariableSpec("kg/s", m_dot),
                "h_in": VariableSpec("J/kg", h_in),
                "h_out": VariableSpec("J/kg", h_out),
            },
            context=ctx_co2_gas,
        )
        self.assertEqual(rep_gas_ok.status, "VERIFIED", rep_gas_ok.explanation)

    def test_p1_difference_convention_transient_coil_shr_tol_and_hg_hf_ordering(self) -> None:
        # P1-1: reference_convention="difference" allows 0 K or 0 Pa regardless of symbol prefix
        rep_diff = verify_engineering_answer(
            "SH = T_suc - T_dew",
            {
                "SH": VariableSpec("K", 0.0, reference_convention="difference"),
                "T_suc": VariableSpec("K", 278.0),
                "T_dew": VariableSpec("K", 278.0),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(rep_diff.status, "VERIFIED", rep_diff.explanation)

        rep_fl_diff = verify_engineering_answer(
            "DeltaP_v = P_1 - P_2",
            {
                "DeltaP_v": VariableSpec("Pa", 0.0),
                "P_1": VariableSpec("Pa", 200e3),
                "P_2": VariableSpec("Pa", 200e3),
            },
            domain="fluid_systems",
        )
        self.assertEqual(rep_fl_diff.status, "VERIFIED", rep_fl_diff.explanation)

        # P1-2: instantaneous Q_total = Q_sens + Q_lat checked in transient mode, strict rel_tol on SHR, h_g >= h_f
        rep_tr_bad = verify_engineering_answer(
            "dE_dt = Q_total - Q_loss",
            {
                "dE_dt": VariableSpec("W", 10000.0),
                "Q_total": VariableSpec("W", 15000.0),
                "Q_loss": VariableSpec("W", 5000.0),
                "Q_sens": VariableSpec("W", 9000.0),
                "Q_lat": VariableSpec("W", 3000.0),  # 9000 + 3000 = 12000 != 15000!
            },
            domain="thermo_hvac",
            assumptions={"regime": "transient"},
        )
        self.assertEqual(rep_tr_bad.status, "ERROR_DETECTED")
        self.assertIn("sensible/latent", rep_tr_bad.explanation.lower())

        # Strict rel_tol=1e-4 catches 5e-4 SHR error (not masked by hardcoded 1e-3 floor)
        rep_shr_tol = verify_engineering_answer(
            "Q_total = Q_sens + Q_lat",
            {
                "Q_total": VariableSpec("W", 12000.0),
                "Q_sens": VariableSpec("W", 9000.0),
                "Q_lat": VariableSpec("W", 3000.0),
                "SHR": VariableSpec("1", 0.7505),
            },
            domain="thermo_hvac",
            rel_tol=1e-4,
        )
        self.assertEqual(rep_shr_tol.status, "ERROR_DETECTED")
        self.assertIn("sensible heat ratio", rep_shr_tol.explanation.lower())

        # Swapped h_g < h_f caught numerically
        rep_hswap = verify_engineering_answer(
            "h_mix = h_f + x_q * (h_g - h_f)",
            {
                "h_mix": VariableSpec("kJ/kg", 300.0),
                "h_f": VariableSpec("kJ/kg", 400.0),
                "h_g": VariableSpec("kJ/kg", 200.0),
                "x_q": VariableSpec("1", 0.5),
            },
            domain="thermo_hvac",
        )
        self.assertEqual(rep_hswap.status, "ERROR_DETECTED")
        self.assertIn("saturation enthalpy", rep_hswap.explanation.lower())


if __name__ == "__main__":
    unittest.main()
