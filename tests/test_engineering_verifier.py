# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for the hardened BPE trie, PyTorch role-mask checks, rational
units/expression engine, thermo_hvac domain package, unified verification API,
and closed-loop generate-check-revise-recheck orchestration.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    BPEPrefixTrie,
    EngineeringContext,
    EngineeringVerificationLoop,
    EquipmentContext,
    HARD_MASK_VALUE,
    HAS_COOLPROP,
    InvalidPrefixError,
    StatePointSpec,
    VariableSpec,
    are_algebraically_equivalent,
    convert_value,
    parse_unit,
    verify_engineering_answer,
)

try:
    import torch
    from orthog_physguard import RecursiveOrthogonalSubspaceModule

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestHardenedBPETrieInvalidPrefix(unittest.TestCase):
    def test_invalid_prefix_stops_safely_at_eos(self) -> None:
        trie = BPEPrefixTrie(vocab_size=12, eos_token_id=11)
        trie.insert([1, 2, 3])
        self.assertTrue(trie.has_valid_continuation())
        self.assertFalse(trie.advance(9))  # dead state
        self.assertFalse(trie.has_valid_continuation())

        logits = [0.2] * 12
        logits[0] = 9.0
        logits[11] = -2.0
        res = trie.apply_logit_mask_checked(logits, lam=math.inf, on_invalid_prefix="stop_eos")
        self.assertTrue(res.should_stop)
        self.assertFalse(res.has_valid_continuation)
        self.assertEqual(res.allowed_count, 0)
        # EOS must be the sole argmax (never token 0!)
        masked = res.masked_logits
        self.assertEqual(masked[0], HARD_MASK_VALUE)
        self.assertEqual(masked[11], -2.0)
        argmax_tok = max(range(12), key=lambda idx: masked[idx])
        self.assertEqual(argmax_tok, 11)

    def test_invalid_prefix_raises_when_requested_or_no_eos(self) -> None:
        trie = BPEPrefixTrie(vocab_size=10, eos_token_id=9)
        trie.insert([1, 2])
        trie.advance(8)
        with self.assertRaises(InvalidPrefixError):
            trie.apply_logit_mask([0.0] * 10, lam=math.inf, on_invalid_prefix="raise")

        trie_no_eos = BPEPrefixTrie(vocab_size=10, eos_token_id=-1)
        trie_no_eos.insert([1, 2])
        trie_no_eos.advance(8)
        with self.assertRaises(InvalidPrefixError):
            trie_no_eos.apply_logit_mask([0.0] * 10, lam=math.inf, on_invalid_prefix="stop_eos")


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestPyTorchRoleMaskValidation(unittest.TestCase):
    def test_role_mask_shape_range_and_empty_hard_validation(self) -> None:
        mod = RecursiveOrthogonalSubspaceModule(d_model=12, num_roles=3, subspace_dim=2)
        x = torch.randn(2, 4, 12)

        # Wrong last dimension
        with self.assertRaises(ValueError):
            mod(x, active_role_mask=torch.ones(2, 4, 2))

        # Out-of-range values
        with self.assertRaises(ValueError):
            mod(x, active_role_mask=torch.tensor([1.2, 0.0, 1.0]))

        # All-zero row under hard coupling raises unless allow_empty_hard=True
        with self.assertRaises(ValueError):
            mod(x, active_role_mask=torch.zeros(2, 4, 3), hard=True)

        # Allowed when allow_empty_hard=True
        out = mod(x, active_role_mask=torch.zeros(2, 4, 3), hard=True, allow_empty_hard=True)
        self.assertEqual(out.shape, x.shape)

    def test_project_logits_safe_eos_on_empty_mask(self) -> None:
        logits = torch.tensor([[5.0, 1.0, 2.0, -0.5]])
        empty = torch.tensor([[False, False, False, False]])
        with self.assertRaises(ValueError):
            RecursiveOrthogonalSubspaceModule.project_logits(logits, empty, lam=math.inf)

        safe = RecursiveOrthogonalSubspaceModule.project_logits(logits, empty, lam=math.inf, eos_token_id=3)
        self.assertEqual(int(torch.argmax(safe[0]).item()), 3)
        self.assertEqual(safe[0, 0].item(), HARD_MASK_VALUE)


class TestUnitsAndExpressionEngine(unittest.TestCase):
    def test_unit_conversions_and_compound_parsing(self) -> None:
        self.assertAlmostEqual(convert_value(1.0, "ton_ref", "kW"), 3.516852842, places=6)
        self.assertAlmostEqual(convert_value(100.0, "degC", "K"), 373.15, places=6)
        self.assertAlmostEqual(convert_value(68.0, "degF", "degC"), 20.0, places=6)
        self.assertAlmostEqual(convert_value(10.0, "BTU/h", "W"), 2.9307107, places=5)
        u_htc = parse_unit("W/(m^2*K)")
        self.assertEqual(str(u_htc.dims), "[M T^-3 Theta^-1]")
        with self.assertRaises(ValueError):
            convert_value(1.0, "W", "Pa")

    def test_fractional_powers_and_math_functions(self) -> None:
        vars_db = {
            "Nu": VariableSpec("1", value=130.0),
            "Re": VariableSpec("1", value=50000.0),
            "Pr": VariableSpec("1", value=7.0),
        }
        # 0.023 * 50000^0.8 * 7^0.4 = 287.17 -> check with exact value
        nu_exact = 0.023 * (50000.0 ** 0.8) * (7.0 ** 0.4)
        vars_db["Nu"] = VariableSpec("1", value=nu_exact)
        rep = verify_engineering_answer("Nu = 0.023 * Re^0.8 * Pr^0.4", vars_db)
        self.assertEqual(rep.status, "VERIFIED", rep.explanation)

        # sqrt on dimensional quantity: v = sqrt(2*g*h)
        vars_v = {"v": "m/s", "g": "m/s^2", "h": "m"}
        rep_v = verify_engineering_answer("v = sqrt(2*g*h)", vars_v)
        self.assertTrue(rep_v.dimensional_consistent)
        self.assertEqual(rep_v.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

        # Transcendental dimensional violation: ln(dT1 - dT2)
        vars_lmtd = {"LMTD": "K", "dT1": "K", "dT2": "K"}
        rep_bad_ln = verify_engineering_answer("LMTD = (dT1 - dT2) / ln(dT1 - dT2)", vars_lmtd)
        self.assertEqual(rep_bad_ln.status, "ERROR_DETECTED")
        self.assertFalse(rep_bad_ln.dimensional_consistent)
        self.assertIn("dimensionless", rep_bad_ln.explanation.lower())

    def test_missing_definitions_and_unsupported_expressions(self) -> None:
        rep_miss = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {"Q_dot": "W", "h_conv": "W/(m^2*K)", "T1": "K", "T2": "K"},
        )
        self.assertEqual(rep_miss.status, "MISSING_DEFINITIONS")
        self.assertEqual(rep_miss.missing_variables, ["A_area"])

        rep_unsup = verify_engineering_answer(
            "Q_dot = integrate(h_conv * (T1 - T2), A_area)",
            {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
        )
        self.assertEqual(rep_unsup.status, "UNSUPPORTED_EXPRESSION")


class TestThermoHVACDomainAndVerifier(unittest.TestCase):
    def test_before_and_after_heat_transfer_walkthrough(self) -> None:
        vars_ht = {
            "Q_dot": VariableSpec("W", description="Heat transfer rate"),
            "h_conv": VariableSpec("W/(m^2*K)", description="Convective heat transfer coefficient"),
            "A_area": VariableSpec("m^2", description="Surface area"),
            "T1": VariableSpec("K", description="Surface temperature"),
            "T2": VariableSpec("K", description="Fluid bulk temperature"),
        }
        # Step 1: Missing A_area -> caught explicitly as W vs W/m^2
        bad = verify_engineering_answer("Q_dot = h_conv*(T1 - T2)", vars_ht)
        self.assertEqual(bad.status, "ERROR_DETECTED")
        self.assertFalse(bad.dimensional_consistent)
        self.assertIn("W", bad.explanation)
        self.assertIn("W/m^2", bad.explanation)
        self.assertIn("m^2", bad.explanation)

        # Step 2: Revised with A_area (symbolic) -> dimensionally consistent, honestly noting assumptions unverified
        good = verify_engineering_answer("Q_dot = h_conv*A_area*(T1 - T2)", vars_ht)
        self.assertTrue(good.dimensional_consistent)
        self.assertEqual(good.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertTrue(len(good.unverified_aspects) >= 1)

    def test_unit_scale_and_affine_temperature_catches(self) -> None:
        # kW on LHS vs W on RHS -> unit scale mismatch!
        rep_kw = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {"Q_dot": "kW", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
        )
        self.assertEqual(rep_kw.status, "ERROR_DETECTED")
        self.assertTrue(rep_kw.dimensional_consistent)
        self.assertFalse(rep_kw.unit_scale_consistent)

        # degC in T^4 Stefan-Boltzmann -> affine temperature error!
        rep_rad = verify_engineering_answer(
            "Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
            {
                "Q_dot": "W",
                "eps_rad": "1",
                "sigma_SB": "W/(m^2*K^4)",
                "A_area": "m^2",
                "T1": "degC",
                "T2": "degC",
            },
        )
        self.assertEqual(rep_rad.status, "ERROR_DETECTED")
        self.assertIn("affine temperature", rep_rad.explanation.lower())

        # degC - degC inside linear convection IS valid (same affine scale -> exact interval dK)!
        rep_c_diff = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("degC", value=80.0),
                "T2": VariableSpec("degC", value=30.0),
            },
        )
        self.assertEqual(rep_c_diff.status, "VERIFIED", rep_c_diff.explanation)

    def test_carnot_hx_pinch_crossflow_and_unverified_multiplier(self) -> None:
        # Carnot cooling COP violation: T_evap=275 K, T_cond=315 K -> Carnot COP_c = 6.875; claim COP_c = 8.5
        rep_carnot = verify_engineering_answer(
            "COP_c = Q_evap / W_comp",
            {
                "COP_c": VariableSpec("1", value=8.5),
                "Q_evap": VariableSpec("W", value=8500.0),
                "W_comp": VariableSpec("W", value=1000.0),
                "T_evap": VariableSpec("K", value=275.0),
                "T_cond": VariableSpec("K", value=315.0),
            },
        )
        self.assertEqual(rep_carnot.status, "ERROR_DETECTED")
        self.assertIn("carnot", rep_carnot.explanation.lower())

        # Crossflow HX missing LMTD correction factor F
        rep_cross = verify_engineering_answer(
            "Q_dot = U * A_area * LMTD",
            {"Q_dot": "W", "U": "W/(m^2*K)", "A_area": "m^2", "LMTD": "K"},
            assumptions={"flow_arrangement": "crossflow"},
        )
        self.assertEqual(rep_cross.status, "ERROR_DETECTED")
        self.assertIn("correction factor", rep_cross.explanation.lower())

        # Parallel-flow temperature cross
        rep_pinch = verify_engineering_answer(
            "Q_dot = m_dot * c_p * (T_c_out - T_c_in)",
            {
                "Q_dot": VariableSpec("W", value=20000.0),
                "m_dot": VariableSpec("kg/s", value=0.25),
                "c_p": VariableSpec("J/(kg*K)", value=4000.0),
                "T_h_in": VariableSpec("K", value=360.0),
                "T_h_out": VariableSpec("K", value=325.0),
                "T_c_in": VariableSpec("K", value=310.0),
                "T_c_out": VariableSpec("K", value=330.0),  # > T_h_out in parallel flow!
            },
            assumptions={"flow_arrangement": "parallel"},
        )
        self.assertEqual(rep_pinch.status, "ERROR_DETECTED")
        self.assertIn("parallel-flow", rep_pinch.explanation.lower())

        # Unexplained dimensionless multiplier (dimensionally valid, physically unverified!)
        rep_unv = verify_engineering_answer(
            "Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", value=8500.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
        )
        self.assertEqual(rep_unv.status, "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
        self.assertTrue(rep_unv.dimensional_consistent)
        self.assertTrue(any("1.7" in u for u in rep_unv.unverified_aspects))


class TestClosedVerificationLoop(unittest.TestCase):
    def test_loop_catches_revises_and_verifies(self) -> None:
        responses = [
            "Q_dot = h_conv * (T1 - T2)",
            "Q_dot = h_conv * A_area * (T1 - T2)",
        ]

        def mock_llm(prompt: str, attempt: int, prev_report) -> str:
            if attempt == 2:
                self.assertIsNotNone(prev_report)
                self.assertIn("W/m^2", prev_report.llm_feedback)
            return responses[attempt - 1]

        loop = EngineeringVerificationLoop(mock_llm, max_retries=2)
        res = loop.run(
            "Write convective heat transfer rate Q_dot.",
            {
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
        )
        self.assertEqual(res.final_status, "VERIFIED")
        self.assertTrue(res.corrected)
        self.assertEqual(res.attempts_used, 2)
        self.assertEqual(res.initial_status, "ERROR_DETECTED")

    def test_loop_returns_unresolved_after_max_retries(self) -> None:
        def stubborn_llm(prompt: str, attempt: int, prev_report) -> str:
            return "Q_dot = h_conv * (T1 - T2)"  # never adds A_area

        loop = EngineeringVerificationLoop(stubborn_llm, max_retries=2)
        res = loop.run(
            "Write convective heat transfer rate Q_dot.",
            {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
        )
        self.assertEqual(res.final_status, "UNRESOLVED")
        self.assertFalse(res.corrected)
        self.assertEqual(res.attempts_used, 3)  # 1 initial + 2 retries
        self.assertIn("Exhausted 2 revision retries", res.unresolved_reason)


class TestExpandedEngineeringCapabilities(unittest.TestCase):
    def test_four_stage_separated_checks_and_reviewable_report(self) -> None:
        rep = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
            rel_tol=1e-4,
        )
        self.assertEqual(rep.checks["syntax"].status, "passed")
        self.assertEqual(rep.checks["dimensions"].status, "passed")
        self.assertEqual(rep.checks["numerical"].status, "passed")
        self.assertEqual(rep.checks["physical_constraints"].status, "passed")
        self.assertEqual(rep.tolerances["rel_tol"], 1e-4)
        md = rep.to_markdown()
        self.assertIn("Stage-by-Stage Results", md)
        self.assertIn("VERIFIED", md)

        # Purely symbolic -> syntax & dimensions passed, numerical & physical_constraints unverified
        rep_sym = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
        )
        self.assertEqual(rep_sym.checks["syntax"].status, "passed")
        self.assertEqual(rep_sym.checks["dimensions"].status, "passed")
        self.assertEqual(rep_sym.checks["numerical"].status, "unverified")
        self.assertEqual(rep_sym.checks["physical_constraints"].status, "unverified")

    def test_gauge_vs_absolute_pressure_conventions(self) -> None:
        # 0 psig == 101325 Pa abs (~14.6959 psia)
        self.assertAlmostEqual(convert_value(0.0, "psig", "Pa"), 101325.0, places=3)
        self.assertAlmostEqual(convert_value(100.0, "psig", "psia"), 114.6959488, places=4)

        # Valid gauge pressure difference: dP = P1[psig] - P2[psig]
        rep_dp = verify_engineering_answer(
            "dP = P1 - P2",
            {
                "dP": VariableSpec("psi", value=20.0),
                "P1": VariableSpec("psig", value=120.0),
                "P2": VariableSpec("psig", value=100.0),
            },
        )
        self.assertEqual(rep_dp.status, "VERIFIED", rep_dp.explanation)

        # Invalid pressure ratio using gauge pressure: r_p = P_dis[psig] / P_suc[psig]
        rep_bad = verify_engineering_answer(
            "r_p = P_dis / P_suc",
            {
                "r_p": VariableSpec("1", value=3.0),
                "P_dis": VariableSpec("psig", value=300.0),
                "P_suc": VariableSpec("psig", value=100.0),
            },
        )
        self.assertEqual(rep_bad.status, "ERROR_DETECTED")
        self.assertIn("gauge pressure", rep_bad.explanation.lower())

    def test_steady_state_vs_transient_and_registry(self) -> None:
        ctx = EngineeringContext(
            equipment=EquipmentContext(
                equipment_type="heat_exchanger",
                regime="transient",
                control_volume="Lumped thermal mass tank",
            )
        )
        ctx.register_variable("Q_in", "W", value=5000.0, description="Heater input")
        ctx.register_variable("Q_loss", "W", value=1000.0, description="Ambient heat loss")
        ctx.register_variable("dE_dt", "W", value=4000.0, description="Rate of internal energy storage")

        # Missing storage term under transient regime -> caught!
        rep_bad = verify_engineering_answer("Q_in = Q_loss", context=ctx)
        self.assertEqual(rep_bad.status, "ERROR_DETECTED")
        self.assertIn("storage", rep_bad.explanation.lower())

        # Including storage term under transient regime -> VERIFIED!
        rep_ok = verify_engineering_answer("dE_dt = Q_in - Q_loss", context=ctx)
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

    def test_compressor_power_and_isentropic_efficiency(self) -> None:
        rep_ok = verify_engineering_answer(
            "W_comp = m_dot * (h_dis - h_suc) / eta_mech",
            {
                "W_comp": VariableSpec("W", value=4000.0),
                "m_dot": VariableSpec("kg/s", value=0.08),
                "h_suc": VariableSpec("J/kg", value=400000.0),
                "h_dis": VariableSpec("J/kg", value=445000.0),
                "h_dis_s": VariableSpec("J/kg", value=436000.0),
                "eta_is": VariableSpec("1", value=0.80),
                "eta_mech": VariableSpec("1", value=0.90),
                "P_suc": VariableSpec("kPa", value=400.0),
                "P_dis": VariableSpec("kPa", value=1600.0),
            },
        )
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)

        # Impossible h_dis < h_dis_s -> 2nd-Law compressor violation!
        rep_bad = verify_engineering_answer(
            "W_comp = m_dot * (h_dis - h_suc)",
            {
                "W_comp": VariableSpec("W", value=2400.0),
                "m_dot": VariableSpec("kg/s", value=0.08),
                "h_suc": VariableSpec("J/kg", value=400000.0),
                "h_dis": VariableSpec("J/kg", value=430000.0),
                "h_dis_s": VariableSpec("J/kg", value=436000.0),
            },
        )
        self.assertEqual(rep_bad.status, "ERROR_DETECTED")
        self.assertIn("isentropic", rep_bad.explanation.lower())

    @unittest.skipUnless(HAS_COOLPROP, "CoolProp not installed")
    def test_coolprop_refrigerant_and_compressor_verification(self) -> None:
        from CoolProp.CoolProp import PropsSI

        p_suc = 900e3   # 900 kPa R410A suction (~4 C sat, superheated to 285 K)
        t_suc = 285.0
        p_dis = 2600e3  # 2600 kPa discharge
        h_suc = float(PropsSI("H", "P", p_suc, "T", t_suc, "R410A"))
        s_suc = float(PropsSI("S", "P", p_suc, "T", t_suc, "R410A"))
        h_dis_s = float(PropsSI("H", "P", p_dis, "S", s_suc, "R410A"))
        eta_is_true = 0.75
        h_dis_true = h_suc + (h_dis_s - h_suc) / eta_is_true
        m_dot = 0.05
        w_comp = m_dot * (h_dis_true - h_suc)

        ctx = EngineeringContext(
            equipment=EquipmentContext(equipment_type="compressor", refrigerant="R410A"),
            state_points={
                "suction": StatePointSpec("suction", "R410A", P=p_suc, T=t_suc, reported_h=h_suc),
            },
        )
        vars_comp = {
            "W_comp": VariableSpec("W", value=w_comp),
            "m_dot": VariableSpec("kg/s", value=m_dot),
            "h_suc": VariableSpec("J/kg", value=h_suc),
            "h_dis": VariableSpec("J/kg", value=h_dis_true),
            "P_suc": VariableSpec("Pa", value=p_suc),
            "T_suc": VariableSpec("K", value=t_suc),
            "P_dis": VariableSpec("Pa", value=p_dis),
            "eta_is": VariableSpec("1", value=eta_is_true),
        }
        rep_ok = verify_engineering_answer("W_comp = m_dot * (h_dis - h_suc)", vars_comp, context=ctx)
        self.assertEqual(rep_ok.status, "VERIFIED", rep_ok.explanation)
        self.assertIn("compressor", rep_ok.coolprop_properties)

        # Hallucinated discharge enthalpy BELOW isentropic minimum -> caught by CoolProp!
        vars_bad = dict(vars_comp)
        vars_bad["h_dis"] = VariableSpec("J/kg", value=h_dis_s - 5000.0)
        vars_bad["W_comp"] = VariableSpec("W", value=m_dot * (h_dis_s - 5000.0 - h_suc))
        rep_bad = verify_engineering_answer("W_comp = m_dot * (h_dis - h_suc)", vars_bad, context=ctx)
        self.assertEqual(rep_bad.status, "ERROR_DETECTED")
        self.assertIn("2nd-law compressor violation", rep_bad.explanation.lower())

    def test_equivalent_algebraic_forms_unfamiliar_symbols_and_timeouts(self) -> None:
        vars_custom = {
            "q_wall": VariableSpec("W", value=2500.0),
            "alpha_film": VariableSpec("W/(m^2*K)", value=25.0),
            "S_plate": VariableSpec("m^2", value=4.0),
            "theta_hot": VariableSpec("K", value=325.0),
            "theta_amb": VariableSpec("K", value=300.0),
        }
        # Completely unfamiliar symbol names outside any predefined catalog!
        rep_u = verify_engineering_answer("q_wall / (S_plate * (theta_hot - theta_amb)) = alpha_film", vars_custom)
        self.assertEqual(rep_u.status, "VERIFIED", rep_u.explanation)

        eq_ok, msg = are_algebraically_equivalent(
            "q_wall = alpha_film * S_plate * (theta_hot - theta_amb)",
            "alpha_film = q_wall / (S_plate * (theta_hot - theta_amb))",
            vars_custom,
        )
        self.assertTrue(eq_ok, msg)

        # Cooperative timeout test (0 ms budget -> clean TIMEOUT)
        rep_to = verify_engineering_answer("q_wall = alpha_film * S_plate * (theta_hot - theta_amb)", vars_custom, timeout_ms=0.0)
        self.assertEqual(rep_to.status, "TIMEOUT")

        loop_to = EngineeringVerificationLoop(lambda p, a, r: "q_wall = 1", max_retries=2, timeout_s=0.0)
        lres = loop_to.run("test", vars_custom)
        self.assertEqual(lres.final_status, "UNRESOLVED")
        self.assertIn("timeout", lres.unresolved_reason.lower())


if __name__ == "__main__":
    unittest.main()
