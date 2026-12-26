# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for Stage 5: Exact Symbolic Governing-Equation & Term-Level Law Verification."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    GOVERNING_LAWS,
    GoverningLaw,
    OrthogonalStructureStore,
    VariableSpec,
    list_governing_laws,
    register_governing_law,
    verify_engineering_answer,
    verify_governing_law,
)


class TestGoverningLawRegistry(unittest.TestCase):
    def test_registry_has_50_laws_across_all_four_domains(self) -> None:
        all_laws = list_governing_laws()
        self.assertGreaterEqual(len(all_laws), 60)
        self.assertGreaterEqual(len(GOVERNING_LAWS), 60)
        for domain in ("mechanics_structures", "thermo_hvac", "electrical_circuits", "fluid_systems"):
            self.assertGreaterEqual(len(list_governing_laws(domain)), 10, f"Domain {domain} too sparse")

    def test_extended_laws_exact_constants_and_rearrangements(self) -> None:
        pass_cases = [
            ("delta_max = (5/384) * w_dist * L_beam^4 / (E_mod * I_xx)", "simply_supported_center_deflection"),
            ("2 * E_cap = C_cap * V^2", "capacitor_energy"),
            ("omega_0^2 * L_ind * C_cap = 1", "rlc_resonant_frequency"),
            ("Q_vol = pi * dP * r_pipe^4 / (8 * mu * L_pipe)", "hagen_poiseuille_flow"),
            ("Ma^2 = v^2 / (gamma_gas * R_spec * T_abs)", "mach_number"),
            ("Q_dot * L_wall = k_th * A_area * (T1 - T2)", "fourier_conduction_1d"),
            ("COP_carnot * (T_cond - T_evap) = T_evap", "carnot_cooling_cop"),
            ("omega_d^2 = omega_n^2 * (1 - zeta^2)", "damped_natural_frequency"),
            ("F_drag = 0.5 * rho * v^2 * C_d * A_ref", "drag_force"),
        ]
        for eq, law_id in pass_cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "passed", f"{law_id}: {res.summary}")

        fail_cases = [
            ("E_cap = C_cap * V^2", "capacitor_energy", "constant_factor"),
            ("Q_vol = pi * dP * r_pipe^4 / (4 * mu * L_pipe)", "hagen_poiseuille_flow", "constant_factor"),
            ("delta_max = 5 * w_dist * L_beam^4 / (192 * E_mod * I_xx)", "simply_supported_center_deflection", "constant_factor"),
            ("F_drag = rho * v^2 * C_d * A_ref", "drag_force", "constant_factor"),
        ]
        for eq, law_id, want_defect in fail_cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.defect_type, want_defect)

    def test_register_custom_governing_law(self) -> None:
        custom = GoverningLaw(
            law_id="_test_custom_ideal_spring",
            name="Hooke Spring Force",
            domain="mechanics_structures",
            canonical_equation="F_s = k_s * x_d",
            canonical_symbols={"F_s": "spring force", "k_s": "stiffness", "x_d": "displacement"},
            positive_symbols=("k_s",),
        )
        register_governing_law(custom)
        try:
            res_ok = verify_governing_law("x_d = F_s / k_s", "_test_custom_ideal_spring")
            self.assertEqual(res_ok.status, "passed")
            self.assertTrue(res_ok.algebraically_equivalent)
            res_bad = verify_governing_law("F_s = 2 * k_s * x_d", "_test_custom_ideal_spring")
            self.assertEqual(res_bad.status, "failed")
            self.assertEqual(res_bad.defect_type, "constant_factor")
        finally:
            GOVERNING_LAWS.pop("_test_custom_ideal_spring", None)


class TestExactSymbolicEquivalence(unittest.TestCase):
    def test_valid_algebraic_rearrangements(self) -> None:
        cases = [
            ("F = m * a", "newton_second_law"),
            ("a = F / m", "newton_second_law"),
            ("m = F / a", "newton_second_law"),
            ("F - m * a = 0", "newton_second_law"),
            ("F / (m * a) = 1", "newton_second_law"),
            ("2 * KE = m * v^2", "kinetic_energy"),
            ("KE = 0.5 * m * v^2", "kinetic_energy"),
            ("omega_n^2 = k_stiff / m_mass", "harmonic_frequency"),
            ("k_stiff = m_mass * omega_n^2", "harmonic_frequency"),
            ("P_2 - P_1 + 0.5 * rho * (v_2^2 - v_1^2) + rho * g * (z_2 - z_1) = 0", "bernoulli_steady"),
            ("q_pipe * ln(r_out / r_in) = 2 * pi * k_ins * L_run * (T_inner - T_outer)", "cylindrical_conduction"),
            ("q_pipe = -2 * pi * k_ins * L_run * (T_inner - T_outer) / ln(r_in / r_out)", "cylindrical_conduction"),
            ("dT1 / dT2 = exp(U * A_area * (dT1 - dT2) / Q_dot)", "counterflow_lmtd"),
            ("ln(dT1 / dT2) = U * A_area * (dT1 - dT2) / Q_dot", "counterflow_lmtd"),
            ("V_out * (R1 + R2) = V_in * R2", "voltage_divider"),
        ]
        for eq, law_id in cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "passed", f"{eq} failed {law_id}: {res.summary} | {res.diagnostics}")
                self.assertTrue(res.algebraically_equivalent)
                self.assertEqual(res.defect_type, "none")

    def test_exact_decimal_no_rounding_patch(self) -> None:
        # 0.5 equals 1/2 exactly -> PASS
        res_half = verify_governing_law("KE = 0.5 * m * v^2", "kinetic_energy")
        self.assertEqual(res_half.status, "passed")

        # 0.33 is 33/100 != 1/3 -> MUST FAIL with constant_factor (ratio = 99/100)
        res_033 = verify_governing_law(
            "delta_tip = 0.33 * F_tip * L_beam^3 / (E_mod * I_xx)",
            "cantilever_tip_deflection",
        )
        self.assertEqual(res_033.status, "failed")
        self.assertEqual(res_033.defect_type, "constant_factor")
        self.assertIn("99/100", res_033.summary)


class TestZeroNumericDefectClassification(unittest.TestCase):
    def test_constant_factor_defects(self) -> None:
        cases = [
            ("KE = m * v^2", "kinetic_energy"),
            ("delta_tip = F_tip * L_beam^3 / (E_mod * I_xx)", "cantilever_tip_deflection"),
            ("P_cr = E_mod * I_xx / L_eff^2", "euler_buckling"),
            ("h_f = f_d * (L_pipe / D_pipe) * (v^2 / g)", "darcy_weisbach"),
            ("v_jet = sqrt(g * H)", "torricelli_velocity"),
            ("m = KE / v^2", "kinetic_energy"),  # rearranged constant-factor defect!
        ]
        for eq, law_id in cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertFalse(res.algebraically_equivalent)
                self.assertEqual(res.defect_type, "constant_factor", f"Got {res.defect_type}: {res.summary}")

    def test_sign_inversion_defects(self) -> None:
        cases = [
            ("Q_dot = h_conv * A_area * (T1 + T2)", "newton_cooling"),
            ("Q_dot = h_conv * A_area * (T2 - T1)", "newton_cooling"),
            ("dE_dt = Q_loss - Q_in", "transient_energy_balance"),
            ("Q_dot = eps_rad * sigma_SB * A_area * (T1^4 + T2^4)", "stefan_boltzmann"),
            ("V_out = V_in * R2 / (R1 - R2)", "voltage_divider"),
            ("v_jet = -sqrt(2 * g * H)", "torricelli_velocity"),
            ("P_1 - 0.5 * rho * v_1^2 + rho * g * z_1 = P_2 + 0.5 * rho * v_2^2 + rho * g * z_2", "bernoulli_steady"),
        ]
        for eq, law_id in cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.defect_type, "sign_inversion", f"Got {res.defect_type}: {res.summary}")

    def test_missing_and_spurious_terms(self) -> None:
        missing_cases = [
            ("P_1 + rho * g * z_1 = P_2 + rho * g * z_2", "bernoulli_steady"),
            ("P_1 + 0.5 * rho * v_1^2 = P_2 + 0.5 * rho * v_2^2", "bernoulli_steady"),
            ("dE_dt = Q_in", "transient_energy_balance"),
            ("I_total = I_b1", "kcl_two_branch"),
            ("Q_dot = h_conv * A_area * T1", "newton_cooling"),
        ]
        for eq, law_id in missing_cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.defect_type, "missing_term", f"Got {res.defect_type}: {res.summary}")

        spurious_cases = [
            ("F = m * a + F_drag", "newton_second_law"),
            ("KE = 0.5 * m * v^2 + m * g * h", "kinetic_energy"),
            ("Q_dot = h_conv * A_area * (T1 - T2) + Q_rad", "newton_cooling"),
            ("P_1 + 0.5 * rho * v_1^2 + rho * g * z_1 + P_loss = P_2 + 0.5 * rho * v_2^2 + rho * g * z_2", "bernoulli_steady"),
        ]
        for eq, law_id in spurious_cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.defect_type, "spurious_term", f"Got {res.defect_type}: {res.summary}")

    def test_functional_form_and_exponent_defects(self) -> None:
        cases = [
            ("Q_dot = U * A_area * (dT1 + dT2) / 2", "counterflow_lmtd"),
            ("Q_dot = eps_rad * sigma_SB * A_area * (T1 - T2)^4", "stefan_boltzmann"),
            ("COP_c = W_comp / Q_evap", "cooling_cop"),
            ("W_shaft = rho * g * Q_vol * H_pump * eta_pump", "pump_shaft_power"),
            ("V_out = V_in * R1 / (R1 + R2)", "voltage_divider"),
            ("h_f = f_d * (D_pipe / L_pipe) * (v^2 / (2 * g))", "darcy_weisbach"),
            ("KE = 0.5 * m * v^3", "kinetic_energy"),
        ]
        for eq, law_id in cases:
            with self.subTest(eq=eq, law_id=law_id):
                res = verify_governing_law(eq, law_id)
                self.assertEqual(res.status, "failed")
                self.assertEqual(res.defect_type, "functional_form_or_exponent", f"Got {res.defect_type}: {res.summary}")

    def test_degenerate_missing_symbol_and_errors(self) -> None:
        # Degenerate tautology F = F must fail
        res_taut = verify_governing_law("F = F", "newton_second_law")
        self.assertEqual(res_taut.status, "failed")
        self.assertEqual(res_taut.defect_type, "missing_symbol")

        # Missing multiplicative factor A_area
        res_miss_a = verify_governing_law("Q_dot = h_conv * (T1 - T2)", "newton_cooling")
        self.assertEqual(res_miss_a.status, "failed")
        self.assertEqual(res_miss_a.defect_type, "missing_symbol")

        # Unknown law & parse error
        res_unk = verify_governing_law("F = m * a", "no_such_law")
        self.assertEqual(res_unk.status, "unverified")
        self.assertEqual(res_unk.defect_type, "unknown_law")

        res_parse = verify_governing_law("F + m * a", "newton_second_law")
        self.assertEqual(res_parse.status, "failed")
        self.assertEqual(res_parse.defect_type, "parse_error")


class TestSymbolMappingAndIntegration(unittest.TestCase):
    def test_explicit_symbol_map_and_simultaneous_swap(self) -> None:
        res_ok = verify_governing_law(
            "F_net = m_body * a_x",
            "newton_second_law",
            symbol_map={"F_net": "F", "m_body": "m", "a_x": "a"},
        )
        self.assertEqual(res_ok.status, "passed")
        self.assertTrue(res_ok.algebraically_equivalent)

        # Swapping T1 <-> T2 simultaneously in Newton cooling must be caught as sign_inversion!
        res_swap = verify_governing_law(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            "newton_cooling",
            symbol_map={"T1": "T2", "T2": "T1"},
        )
        self.assertEqual(res_swap.status, "failed")
        self.assertEqual(res_swap.defect_type, "sign_inversion")

    def test_orthogonal_store_role_matching_and_ambiguity_refusal(self) -> None:
        store = OrthogonalStructureStore()
        store.bind("wall", "heat_transfer_rate", "q_wall", "W")
        store.bind("film", "convective_heat_transfer_coefficient", "alpha_film", "W/(m^2*K)")
        store.bind("plate", "surface_area", "S_plate", "m^2")
        store.bind("hot_surface", "temperature", "theta_s", "K")
        store.bind("ambient_fluid", "temperature", "theta_inf", "K")
        store.build_superposition()

        res = verify_governing_law(
            "q_wall = alpha_film * S_plate * (theta_s - theta_inf)",
            "newton_cooling",
            orthogonal_store=store,
        )
        self.assertEqual(res.status, "passed", f"{res.summary} | {res.diagnostics}")
        self.assertEqual(
            res.symbol_mapping,
            {
                "q_wall": "Q_dot",
                "alpha_film": "h_conv",
                "S_plate": "A_area",
                "theta_s": "T1",
                "theta_inf": "T2",
            },
        )

        # Ambiguous identical role names without index/descriptor MUST NOT silently guess
        ambig = OrthogonalStructureStore()
        ambig.bind("node_a", "temperature", "Ta", "K")
        ambig.bind("node_b", "temperature", "Tb", "K")
        ambig.bind("wall", "heat_transfer_rate", "Q_dot", "W")
        ambig.bind("film", "convective_heat_transfer_coefficient", "h_conv", "W/(m^2*K)")
        ambig.bind("plate", "surface_area", "A_area", "m^2")
        ambig.build_superposition()

        res_ambig = verify_governing_law(
            "Q_dot = h_conv * A_area * (Ta - Tb)",
            "newton_cooling",
            orthogonal_store=ambig,
        )
        self.assertEqual(res_ambig.status, "failed")
        self.assertTrue(any("Ambiguous" in d for d in res_ambig.diagnostics))

    def test_verifier_stage5_integration_and_backwards_compatibility(self) -> None:
        vars_ke = {"KE": "J", "m": "kg", "v": "m/s"}

        # Without governing_law -> classic 4-stage report unchanged
        rep4 = verify_engineering_answer("KE = m * v^2", vars_ke, domain="mechanics_structures")
        self.assertNotIn("governing_law", rep4.checks)
        self.assertEqual(rep4.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

        # With governing_law -> Stage 5 catches missing 1/2 even with ZERO numeric values!
        rep5_bad = verify_engineering_answer(
            "KE = m * v^2",
            vars_ke,
            domain="mechanics_structures",
            governing_law="kinetic_energy",
        )
        self.assertIn("governing_law", rep5_bad.checks)
        self.assertEqual(rep5_bad.checks["dimensions"].status, "passed")
        self.assertEqual(rep5_bad.checks["governing_law"].status, "failed")
        self.assertEqual(rep5_bad.status, "ERROR_DETECTED")
        self.assertIn("Governing-law feedback:", rep5_bad.llm_feedback)
        self.assertIn("governing_law", rep5_bad.to_markdown())

        # Valid rearrangement with unfamiliar aliases passes Stage 5 and yields VERIFIED with numeric values
        rep5_ok = verify_engineering_answer(
            "F_net = m_body * a_x",
            {
                "F_net": VariableSpec("N", value=20.0),
                "m_body": VariableSpec("kg", value=4.0),
                "a_x": VariableSpec("m/s^2", value=5.0),
            },
            domain="mechanics_structures",
            governing_law="newton_second_law",
            law_symbol_map={"F_net": "F", "m_body": "m", "a_x": "a"},
        )
        self.assertEqual(rep5_ok.status, "VERIFIED")
        self.assertEqual(rep5_ok.checks["governing_law"].status, "passed")

    def test_graceful_missing_sympy(self) -> None:
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "sympy":
                raise ImportError("Simulated missing sympy")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            res = verify_governing_law("F = m * a", "newton_second_law")
        self.assertEqual(res.status, "unverified")
        self.assertEqual(res.defect_type, "unknown_law")

    def test_verification_certificate_html_export(self) -> None:
        vs = {
            "Q_dot": VariableSpec("W", 5000.0),
            "h_conv": VariableSpec("W/(m^2*K)", 50.0),
            "A_area": VariableSpec("m^2", 2.0),
            "T1": VariableSpec("K", 350.0),
            "T2": VariableSpec("K", 300.0),
        }
        rep = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            vs,
            domain="thermo_hvac",
            governing_law="newton_cooling",
        )
        cert = rep.to_certificate_html(
            variables=vs,
            component_bindings=[{"component": "hx", "role": "heat_rate", "symbol": "Q_dot", "unit": "W"}],
        )
        self.assertIn("Orthog-PhysGuard Verification Certificate", cert)
        self.assertIn("SHA-256 Digest:", cert)
        self.assertIn("VERIFIED", cert)
        self.assertIn("governing_law", cert)
        self.assertIn("Unverified Aspects", cert)


if __name__ == "__main__":
    unittest.main()
