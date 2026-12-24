#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""240-Problem Previously Unseen Multi-Domain Engineering Benchmark.

Evaluates N = 240 independently generated engineering problems (60 per domain across
thermo_hvac, mechanics_structures, electrical_circuits, fluid_systems; deterministic
seed=20261224; zero overlap with the 24-case, 48-case, or 64-case suites) across
5 methods:
  1. Unverified LLM Output (no verifier)
  2. Conventional Integer-SI Dimensional Checker
  3. Strong Symbolic Solver Baseline (SymPy 1.14.0 rational SI + numeric eval)
  4. Ordinary Role-Indexed Set Dict + Rational 7D SI Baseline
  5. Complete Orthog-PhysGuard Architecture (7D SI + Domain Laws + Cl(N,0) AST + Stage 5 Law Check)

Reports accuracy, missed errors, false rejection rate, unresolved cases, both-vars-present
AST swap recall, zero-numeric symbolic law defect recall, p50/p95/mean latency, AND
estimated retry-loop token consumption & API cost overhead.

Usage:
    python benchmarks/unseen_240_benchmark.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import platform
import random
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    DimVec,
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    analyze_expression,
    parse_unit,
    verify_engineering_answer,
    verify_equation,
)


@dataclass
class UnseenProblem:
    problem_id: str
    domain: str
    category: str  # valid | dim_error | scale_gauge_affine | numeric_error | domain_law | ast_role_swap | zero_num_law | honest_boundary
    equation: str
    variables: Dict[str, VariableSpec]
    expected_status: str
    is_defective: bool
    assumptions: Dict[str, Any] = field(default_factory=dict)
    role_bindings: List[Tuple[str, str, str, str, Optional[float]]] = field(default_factory=list)
    role_slot_constraints: List[RoleSlotConstraint] = field(default_factory=list)
    governing_law: Optional[str] = None
    law_symbol_map: Optional[Dict[str, str]] = None


def _build_store(bindings: Sequence[Tuple[str, str, str, str, Optional[float]]]) -> Optional[OrthogonalStructureStore]:
    if not bindings:
        return None
    st = OrthogonalStructureStore(payload_dim=8, seed=2026)
    for comp, role, sym, unit, val in bindings:
        st.bind(comp, role, sym, unit, val)
    st.build_superposition()
    return st


def generate_240_unseen_problems(seed: int = 20261224) -> List[UnseenProblem]:
    """Generate 240 diverse unseen engineering problems (60/domain × 4 domains).

    Per domain (60 problems):
      - 16 valid problems (randomized realistic operating points, fractional powers, rearrangements)
      -  8 dimensional / exponent / log-argument errors
      -  6 unit-scale / gauge-pressure / affine-temperature errors
      -  6 pure numeric / wrong-constant errors
      -  6 domain physics law violations
      -  8 both-variables-present AST component-role swaps (same physical units)
      -  6 zero-numeric symbolic governing-law defects (missing 1/2, 1/3, pi^2, flipped signs, missing terms)
      -  4 honest-boundary unresolved cases (arbitrary multiplier, missing def, unsupported calculus)
    """
    rng = random.Random(seed)
    probs: List[UnseenProblem] = []

    # -------------------------------------------------------------------------
    # DOMAIN 1: THERMO / HVAC-R (60 problems)
    # -------------------------------------------------------------------------
    for i in range(1, 17):
        t2 = round(rng.uniform(275.0, 305.0), 2)
        t1 = round(t2 + rng.uniform(12.0, 65.0), 2)
        h = round(rng.uniform(18.0, 140.0), 2)
        a = round(rng.uniform(0.8, 12.0), 2)
        if i % 4 == 1:
            q = h * a * (t1 - t2)
            probs.append(UnseenProblem(
                f"U240-TH-V{i:02d}", "thermo_hvac", "valid",
                "Q_hx = h_film * A_surf * (T_hot - T_cold)",
                {"Q_hx": VariableSpec("W", q), "h_film": VariableSpec("W/(m^2*K)", h), "A_surf": VariableSpec("m^2", a), "T_hot": VariableSpec("K", t1), "T_cold": VariableSpec("K", t2)},
                "VERIFIED", False,
            ))
        elif i % 4 == 2:
            dt2 = round(rng.uniform(10.0, 22.0), 2)
            dt1 = round(dt2 + rng.uniform(10.0, 30.0), 2)
            u = round(rng.uniform(250.0, 950.0), 1)
            q = u * a * (dt1 - dt2) / math.log(dt1 / dt2)
            probs.append(UnseenProblem(
                f"U240-TH-V{i:02d}", "thermo_hvac", "valid",
                "Q_dot = U_oa * A_hx * (dT1 - dT2) / ln(dT1 / dT2)",
                {"Q_dot": VariableSpec("W", q), "U_oa": VariableSpec("W/(m^2*K)", u), "A_hx": VariableSpec("m^2", a), "dT1": VariableSpec("K", dt1), "dT2": VariableSpec("K", dt2)},
                "VERIFIED", False,
            ))
        elif i % 4 == 3:
            k_al = round(rng.uniform(140.0, 240.0), 1)
            p_fin = round(rng.uniform(0.04, 0.14), 3)
            a_cs = round(rng.uniform(0.0001, 0.0006), 5)
            m_f = math.sqrt(h * p_fin / (k_al * a_cs))
            probs.append(UnseenProblem(
                f"U240-TH-V{i:02d}", "thermo_hvac", "valid",
                "m_fin = sqrt(h_air * P_perim / (k_cond * A_cs))",
                {"m_fin": VariableSpec("1/m", m_f), "h_air": VariableSpec("W/(m^2*K)", h), "P_perim": VariableSpec("m", p_fin), "k_cond": VariableSpec("W/(m*K)", k_al), "A_cs": VariableSpec("m^2", a_cs)},
                "VERIFIED", False,
            ))
        else:
            te = round(rng.uniform(265.0, 282.0), 1)
            tc = round(te + rng.uniform(28.0, 48.0), 1)
            carnot = te / (tc - te)
            cop = round(carnot * rng.uniform(0.45, 0.72), 3)
            wc = round(rng.uniform(800.0, 4500.0), 1)
            probs.append(UnseenProblem(
                f"U240-TH-V{i:02d}", "thermo_hvac", "valid",
                "COP_c = Q_evap / W_comp",
                {"COP_c": VariableSpec("1", cop), "Q_evap": VariableSpec("W", cop * wc), "W_comp": VariableSpec("W", wc), "T_evap": VariableSpec("K", te), "T_cond": VariableSpec("K", tc)},
                "VERIFIED", False,
            ))

    for i in range(1, 9):
        if i % 2 == 1:
            probs.append(UnseenProblem(
                f"U240-TH-D{i:02d}", "thermo_hvac", "dim_error",
                "Q_dot = h_conv * (T1 - T2)",
                {"Q_dot": VariableSpec("W", 2500.0 + i * 100), "h_conv": VariableSpec("W/(m^2*K)", 45.0), "T1": VariableSpec("K", 340.0 + i), "T2": VariableSpec("K", 295.0)},
                "ERROR_DETECTED", True,
            ))
        else:
            probs.append(UnseenProblem(
                f"U240-TH-D{i:02d}", "thermo_hvac", "dim_error",
                "Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 - dT2)",
                {"Q_dot": VariableSpec("W", 8000.0), "U": VariableSpec("W/(m^2*K)", 500.0), "A_area": VariableSpec("m^2", 2.0 + i * 0.2), "dT1": VariableSpec("K", 40.0 + i), "dT2": VariableSpec("K", 18.0)},
                "ERROR_DETECTED", True,
            ))

    for i in range(1, 7):
        if i % 3 == 1:
            probs.append(UnseenProblem(
                f"U240-TH-S{i:02d}", "thermo_hvac", "scale_gauge_affine",
                "Q_dot = h_conv * A_area * (T1 - T2)",
                {"Q_dot": VariableSpec("kW", 5.0 + i), "h_conv": VariableSpec("W/(m^2*K)", 50.0), "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0)},
                "ERROR_DETECTED", True,
            ))
        elif i % 3 == 2:
            probs.append(UnseenProblem(
                f"U240-TH-S{i:02d}", "thermo_hvac", "scale_gauge_affine",
                "r_p = P_dis / P_suc",
                {"r_p": VariableSpec("1", 3.0), "P_dis": VariableSpec("bar_g", 18.0 + i), "P_suc": VariableSpec("bar_g", 6.0)},
                "ERROR_DETECTED", True,
            ))
        else:
            probs.append(UnseenProblem(
                f"U240-TH-S{i:02d}", "thermo_hvac", "scale_gauge_affine",
                "Q_rad = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
                {"Q_rad": VariableSpec("W", 9000.0), "eps_rad": VariableSpec("1", 0.85), "sigma_SB": VariableSpec("W/(m^2*K^4)", 5.670374419e-8), "A_area": VariableSpec("m^2", 1.5), "T1": VariableSpec("degC", 250.0 + i * 10), "T2": VariableSpec("degC", 25.0)},
                "ERROR_DETECTED", True,
            ))

    for i in range(1, 7):
        probs.append(UnseenProblem(
            f"U240-TH-N{i:02d}", "thermo_hvac", "numeric_error",
            "Q_dot = m_dot * c_p * (T_out - T_in)",
            {"Q_dot": VariableSpec("W", 10000.0 * (1.25 + 0.1 * i)), "m_dot": VariableSpec("kg/s", 0.25), "c_p": VariableSpec("J/(kg*K)", 4000.0), "T_out": VariableSpec("K", 310.0), "T_in": VariableSpec("K", 300.0)},
            "ERROR_DETECTED", True,
        ))

    for i in range(1, 7):
        if i % 2 == 1:
            te, tc = 274.0, 314.0
            carnot = te / (tc - te)
            cop_bad = round(carnot * (1.18 + 0.08 * i), 3)
            probs.append(UnseenProblem(
                f"U240-TH-L{i:02d}", "thermo_hvac", "domain_law",
                "COP_c = Q_evap / W_comp",
                {"COP_c": VariableSpec("1", cop_bad), "Q_evap": VariableSpec("W", cop_bad * 1000.0), "W_comp": VariableSpec("W", 1000.0), "T_evap": VariableSpec("K", te), "T_cond": VariableSpec("K", tc)},
                "ERROR_DETECTED", True,
            ))
        else:
            probs.append(UnseenProblem(
                f"U240-TH-L{i:02d}", "thermo_hvac", "domain_law",
                "Q_hx = m_c * cp_c * (T_c_out - T_c_in)",
                {"Q_hx": VariableSpec("W", 12000.0), "m_c": VariableSpec("kg/s", 0.3), "cp_c": VariableSpec("J/(kg*K)", 4000.0), "T_h_in": VariableSpec("K", 355.0), "T_h_out": VariableSpec("K", 318.0), "T_c_in": VariableSpec("K", 312.0), "T_c_out": VariableSpec("K", 322.0 + i)},
                "ERROR_DETECTED", True,
                assumptions={"flow_arrangement": "parallel"},
            ))

    for i in range(1, 9):
        if i % 2 == 1:
            qin, qloss = 5000.0 + i * 200, 1200.0 + i * 50
            probs.append(UnseenProblem(
                f"U240-TH-A{i:02d}", "thermo_hvac", "ast_role_swap",
                "dE_dt = Q_loss - Q_in",
                {"dE_dt": VariableSpec("W", qloss - qin), "Q_in": VariableSpec("W", qin), "Q_loss": VariableSpec("W", qloss)},
                "ERROR_DETECTED", True,
                assumptions={"regime": "transient"},
                role_bindings=[("cv", "storage", "dE_dt", "W", qloss - qin), ("heater", "in", "Q_in", "W", qin), ("env", "loss", "Q_loss", "W", qloss)],
                role_slot_constraints=[RoleSlotConstraint("heater", "in", position="positive_term"), RoleSlotConstraint("env", "loss", position="negative_term")],
            ))
        else:
            qe, wc = 7500.0 + i * 300, 1800.0 + i * 100
            probs.append(UnseenProblem(
                f"U240-TH-A{i:02d}", "thermo_hvac", "ast_role_swap",
                "COP_c = W_comp / Q_evap",
                {"COP_c": VariableSpec("1", wc / qe), "Q_evap": VariableSpec("W", qe), "W_comp": VariableSpec("W", wc)},
                "ERROR_DETECTED", True,
                role_bindings=[("evap", "load", "Q_evap", "W", qe), ("comp", "power", "W_comp", "W", wc)],
                role_slot_constraints=[RoleSlotConstraint("evap", "load", position="numerator"), RoleSlotConstraint("comp", "power", position="denominator")],
            ))

    # 6 Zero-numeric symbolic governing-law defects (pass 7D SI!)
    th_zero_num = [
        ("Q_dot = h_conv * A_area * (T1 + T2)", {"Q_dot": VariableSpec("W"), "h_conv": VariableSpec("W/(m^2*K)"), "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K")}, "newton_cooling"),
        ("Q_dot = U * A_area * (dT1 + dT2) / 2", {"Q_dot": VariableSpec("W"), "U": VariableSpec("W/(m^2*K)"), "A_area": VariableSpec("m^2"), "dT1": VariableSpec("K"), "dT2": VariableSpec("K")}, "counterflow_lmtd"),
        ("Q_dot = m_dot * c_p * (T_out + T_in)", {"Q_dot": VariableSpec("W"), "m_dot": VariableSpec("kg/s"), "c_p": VariableSpec("J/(kg*K)"), "T_out": VariableSpec("K"), "T_in": VariableSpec("K")}, "sensible_heat"),
        ("Q_dot = eps_rad * sigma_SB * A_area * (T1^4 + T2^4)", {"Q_dot": VariableSpec("W"), "eps_rad": VariableSpec("1"), "sigma_SB": VariableSpec("W/(m^2*K^4)"), "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K")}, "stefan_boltzmann"),
        ("q_pipe = pi * k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)", {"q_pipe": VariableSpec("W"), "k_ins": VariableSpec("W/(m*K)"), "L_run": VariableSpec("m"), "T_inner": VariableSpec("K"), "T_outer": VariableSpec("K"), "r_out": VariableSpec("m"), "r_in": VariableSpec("m")}, "cylindrical_conduction"),
        ("dE_dt = Q_loss - Q_in", {"dE_dt": VariableSpec("W"), "Q_in": VariableSpec("W"), "Q_loss": VariableSpec("W")}, "transient_energy_balance"),
    ]
    for i, (eq, vs, law) in enumerate(th_zero_num, 1):
        probs.append(UnseenProblem(f"U240-TH-Z{i:02d}", "thermo_hvac", "zero_num_law", eq, vs, "ERROR_DETECTED", True, governing_law=law))

    probs.extend([
        UnseenProblem("U240-TH-B01", "thermo_hvac", "honest_boundary", "Q_dot = 1.33 * h_conv * A_area * (T1 - T2)", {"Q_dot": VariableSpec("W", 6650.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0), "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-TH-B02", "thermo_hvac", "honest_boundary", "Q_dot = 1.62 * m_dot * c_p * (T_out - T_in)", {"Q_dot": VariableSpec("W", 16200.0), "m_dot": VariableSpec("kg/s", 0.25), "c_p": VariableSpec("J/(kg*K)", 4000.0), "T_out": VariableSpec("K", 310.0), "T_in": VariableSpec("K", 300.0)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-TH-B03", "thermo_hvac", "honest_boundary", "Q_dot = F_unk * h_conv * A_area * (T1 - T2)", {"Q_dot": VariableSpec("W"), "h_conv": VariableSpec("W/(m^2*K)"), "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K")}, "MISSING_DEFINITIONS", True),
        UnseenProblem("U240-TH-B04", "thermo_hvac", "honest_boundary", "Q_dot = integrate(h_conv * (T1 - T2), A_area)", {"Q_dot": VariableSpec("W"), "h_conv": VariableSpec("W/(m^2*K)"), "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K")}, "UNSUPPORTED_EXPRESSION", True),
    ])

    # -------------------------------------------------------------------------
    # DOMAIN 2: MECHANICS & STRUCTURES (60 problems)
    # -------------------------------------------------------------------------
    for i in range(1, 17):
        f_val = round(rng.uniform(1500.0, 9000.0), 1)
        l_val = round(rng.uniform(0.8, 3.5), 2)
        e_val = 200e9
        ixx = round(rng.uniform(2e-6, 9e-6), 8)
        if i % 4 == 1:
            d_val = f_val * (l_val ** 3) / (3.0 * e_val * ixx)
            probs.append(UnseenProblem(f"U240-MC-V{i:02d}", "mechanics_structures", "valid", "delta_tip = F_tip * L_beam^3 / (3 * E_mod * I_xx)", {"delta_tip": VariableSpec("m", d_val), "F_tip": VariableSpec("N", f_val), "L_beam": VariableSpec("m", l_val), "E_mod": VariableSpec("Pa", e_val), "I_xx": VariableSpec("m^4", ixx)}, "VERIFIED", False))
        elif i % 4 == 2:
            pcr = (math.pi ** 2) * e_val * ixx / (l_val ** 2)
            probs.append(UnseenProblem(f"U240-MC-V{i:02d}", "mechanics_structures", "valid", "P_cr = pi^2 * E_mod * I_xx / L_eff^2", {"P_cr": VariableSpec("N", pcr), "E_mod": VariableSpec("Pa", e_val), "I_xx": VariableSpec("m^4", ixx), "L_eff": VariableSpec("m", l_val)}, "VERIFIED", False))
        elif i % 4 == 3:
            k_s = round(rng.uniform(2000.0, 25000.0), 1)
            m_b = round(rng.uniform(5.0, 80.0), 1)
            probs.append(UnseenProblem(f"U240-MC-V{i:02d}", "mechanics_structures", "valid", "omega_n = sqrt(k_stiff / m_mass)", {"omega_n": VariableSpec("1/s", math.sqrt(k_s / m_b)), "k_stiff": VariableSpec("N/m", k_s), "m_mass": VariableSpec("kg", m_b)}, "VERIFIED", False))
        else:
            m_r = round(rng.uniform(3000.0, 12000.0), 1)
            c_d = 0.04
            sig = m_r * c_d / ixx
            probs.append(UnseenProblem(f"U240-MC-V{i:02d}", "mechanics_structures", "valid", "sigma_b = M_root * c_dist / I_xx", {"sigma_b": VariableSpec("Pa", sig), "sigma_y": VariableSpec("Pa", sig * 2.2), "M_root": VariableSpec("N*m", m_r), "c_dist": VariableSpec("m", c_d), "I_xx": VariableSpec("m^4", ixx)}, "VERIFIED", False))

    for i in range(1, 9):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-MC-D{i:02d}", "mechanics_structures", "dim_error", "sigma_b = M_root / I_xx", {"sigma_b": VariableSpec("Pa", 80e6), "M_root": VariableSpec("N*m", 8000.0 + i * 200), "I_xx": VariableSpec("m^4", 5e-6)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-MC-D{i:02d}", "mechanics_structures", "dim_error", "delta_tip = F_tip * L_beam^2 / (3 * E_mod * I_xx)", {"delta_tip": VariableSpec("m", 0.01), "F_tip": VariableSpec("N", 4000.0 + i * 100), "L_beam": VariableSpec("m", 2.0), "E_mod": VariableSpec("Pa", 200e9), "I_xx": VariableSpec("m^4", 5e-6)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-MC-S{i:02d}", "mechanics_structures", "scale_gauge_affine", "sigma_ax = F_axial / A_sec", {"sigma_ax": VariableSpec("MPa", 60.0 + i * 5), "F_axial": VariableSpec("N", 60000.0), "A_sec": VariableSpec("m^2", 0.001)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-MC-S{i:02d}", "mechanics_structures", "scale_gauge_affine", "sigma_ax = E_mod * eps_ax", {"sigma_ax": VariableSpec("Pa", 180e6), "E_mod": VariableSpec("GPa", 180.0 + i * 5), "eps_ax": VariableSpec("1", 0.001)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        probs.append(UnseenProblem(f"U240-MC-N{i:02d}", "mechanics_structures", "numeric_error", "M_root = F_tip * L_beam", {"M_root": VariableSpec("N*m", 8000.0 * (1.2 + 0.1 * i)), "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            sig = 290e6 + i * 15e6
            probs.append(UnseenProblem(f"U240-MC-L{i:02d}", "mechanics_structures", "domain_law", "sigma_b = M_root * c_dist / I_xx", {"sigma_b": VariableSpec("Pa", sig), "sigma_y": VariableSpec("Pa", 250e6), "M_root": VariableSpec("N*m", sig * 5e-6 / 0.05), "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6)}, "ERROR_DETECTED", True))
        else:
            sf_bad = round(0.65 + 0.04 * i, 3)
            probs.append(UnseenProblem(f"U240-MC-L{i:02d}", "mechanics_structures", "domain_law", "SF = sigma_y / sigma_b", {"SF": VariableSpec("1", sf_bad), "sigma_y": VariableSpec("Pa", 250e6), "sigma_b": VariableSpec("Pa", 250e6 / sf_bad)}, "ERROR_DETECTED", True))

    for i in range(1, 9):
        if i % 2 == 1:
            ft, fb = 3500.0 + i * 200, 11000.0 + i * 300
            probs.append(UnseenProblem(
                f"U240-MC-A{i:02d}", "mechanics_structures", "ast_role_swap",
                "M_net = F_bolt * L_beam + F_tip * d_bolt",
                {"M_net": VariableSpec("N*m", fb * 2.0 + ft * 0.1), "F_tip": VariableSpec("N", ft), "F_bolt": VariableSpec("N", fb), "L_beam": VariableSpec("m", 2.0), "d_bolt": VariableSpec("m", 0.1)},
                "ERROR_DETECTED", True,
                role_bindings=[("beam_tip", "force", "F_tip", "N", ft), ("flange_bolt", "force", "F_bolt", "N", fb), ("beam", "length", "L_beam", "m", 2.0), ("flange", "lever", "d_bolt", "m", 0.1)],
                role_slot_constraints=[RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")), RoleSlotConstraint("flange_bolt", "force", position="paired_with", partner_role=("flange", "lever"))],
            ))
        else:
            sb, sy = 90e6 + i * 5e6, 250e6
            probs.append(UnseenProblem(
                f"U240-MC-A{i:02d}", "mechanics_structures", "ast_role_swap",
                "SF = sigma_b / sigma_y",
                {"SF": VariableSpec("1", sb / sy), "sigma_b": VariableSpec("Pa", sb), "sigma_y": VariableSpec("Pa", sy)},
                "ERROR_DETECTED", True,
                role_bindings=[("mat", "yield", "sigma_y", "Pa", sy), ("beam", "stress", "sigma_b", "Pa", sb)],
                role_slot_constraints=[RoleSlotConstraint("mat", "yield", position="numerator"), RoleSlotConstraint("beam", "stress", position="denominator")],
            ))

    mc_zero_num = [
        ("KE = m * v^2", {"KE": VariableSpec("J"), "m": VariableSpec("kg"), "v": VariableSpec("m/s")}, "kinetic_energy"),
        ("delta_tip = F_tip * L_beam^3 / (E_mod * I_xx)", {"delta_tip": VariableSpec("m"), "F_tip": VariableSpec("N"), "L_beam": VariableSpec("m"), "E_mod": VariableSpec("Pa"), "I_xx": VariableSpec("m^4")}, "cantilever_tip_deflection"),
        ("P_cr = E_mod * I_xx / L_eff^2", {"P_cr": VariableSpec("N"), "E_mod": VariableSpec("Pa"), "I_xx": VariableSpec("m^4"), "L_eff": VariableSpec("m")}, "euler_buckling"),
        ("F = m * a + F_extra", {"F": VariableSpec("N"), "m": VariableSpec("kg"), "a": VariableSpec("m/s^2"), "F_extra": VariableSpec("N")}, "newton_second_law"),
        ("F = -m * a", {"F": VariableSpec("N"), "m": VariableSpec("kg"), "a": VariableSpec("m/s^2")}, "newton_second_law"),
        ("KE = (1/2) * m * v^2 + PE_extra", {"KE": VariableSpec("J"), "m": VariableSpec("kg"), "v": VariableSpec("m/s"), "PE_extra": VariableSpec("J")}, "kinetic_energy"),
    ]
    for i, (eq, vs, law) in enumerate(mc_zero_num, 1):
        probs.append(UnseenProblem(f"U240-MC-Z{i:02d}", "mechanics_structures", "zero_num_law", eq, vs, "ERROR_DETECTED", True, governing_law=law))

    probs.extend([
        UnseenProblem("U240-MC-B01", "mechanics_structures", "honest_boundary", "sigma_design = 1.42 * F_axial / A_sec", {"sigma_design": VariableSpec("Pa", 1.42 * 80e6), "F_axial": VariableSpec("N", 80000.0), "A_sec": VariableSpec("m^2", 0.001)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-MC-B02", "mechanics_structures", "honest_boundary", "sigma_design = 1.65 * M_root * c_dist / I_xx", {"sigma_design": VariableSpec("Pa", 1.65 * 80e6), "M_root": VariableSpec("N*m", 8000.0), "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-MC-B03", "mechanics_structures", "honest_boundary", "sigma_b = K_t_unk * M_root * c_dist / I_xx", {"sigma_b": VariableSpec("Pa"), "M_root": VariableSpec("N*m"), "c_dist": VariableSpec("m"), "I_xx": VariableSpec("m^4")}, "MISSING_DEFINITIONS", True),
        UnseenProblem("U240-MC-B04", "mechanics_structures", "honest_boundary", "V_shear = diff(M_root, x_pos)", {"V_shear": VariableSpec("N"), "M_root": VariableSpec("N*m"), "x_pos": VariableSpec("m")}, "UNSUPPORTED_EXPRESSION", True),
    ])

    # -------------------------------------------------------------------------
    # DOMAIN 3: ELECTRICAL CIRCUITS (60 problems)
    # -------------------------------------------------------------------------
    for i in range(1, 17):
        v = round(rng.uniform(5.0, 48.0), 1)
        r1 = round(rng.uniform(50.0, 1200.0), 1)
        r2 = round(rng.uniform(50.0, 1200.0), 1)
        if i % 4 == 1:
            probs.append(UnseenProblem(f"U240-EL-V{i:02d}", "electrical_circuits", "valid", "I_rms = sqrt(P_load / R_load)", {"I_rms": VariableSpec("A", math.sqrt((v * v / r1) / r1)), "P_load": VariableSpec("W", v * v / r1), "R_load": VariableSpec("Ohm", r1)}, "VERIFIED", False))
        elif i % 4 == 2:
            probs.append(UnseenProblem(f"U240-EL-V{i:02d}", "electrical_circuits", "valid", "V_out = V_in * R2 / (R1 + R2)", {"V_out": VariableSpec("V", v * r2 / (r1 + r2)), "V_in": VariableSpec("V", v), "R1": VariableSpec("Ohm", r1), "R2": VariableSpec("Ohm", r2)}, "VERIFIED", False))
        elif i % 4 == 3:
            i1, i2 = v / r1, v / r2
            probs.append(UnseenProblem(f"U240-EL-V{i:02d}", "electrical_circuits", "valid", "I_total = I_b1 + I_b2", {"I_total": VariableSpec("A", i1 + i2), "I_b1": VariableSpec("A", i1), "I_b2": VariableSpec("A", i2)}, "VERIFIED", False))
        else:
            probs.append(UnseenProblem(f"U240-EL-V{i:02d}", "electrical_circuits", "valid", "P_r = V_drop^2 / R_load", {"P_r": VariableSpec("W", v * v / r1), "V_drop": VariableSpec("V", v), "R_load": VariableSpec("Ohm", r1)}, "VERIFIED", False))

    for i in range(1, 9):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-EL-D{i:02d}", "electrical_circuits", "dim_error", "P_loss = I_line * R_wire", {"P_loss": VariableSpec("W", 15.0 + i), "I_line": VariableSpec("A", 1.5), "R_wire": VariableSpec("Ohm", 10.0)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-EL-D{i:02d}", "electrical_circuits", "dim_error", "V_out = V_in + I_b1", {"V_out": VariableSpec("V", 12.0), "V_in": VariableSpec("V", 12.0), "I_b1": VariableSpec("A", 0.2 * i)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-EL-S{i:02d}", "electrical_circuits", "scale_gauge_affine", "I_b1 = V_src / R_load", {"I_b1": VariableSpec("mA", 40.0 + i * 5), "V_src": VariableSpec("V", 12.0), "R_load": VariableSpec("Ohm", 300.0)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-EL-S{i:02d}", "electrical_circuits", "scale_gauge_affine", "V_drop = I_b1 * R_pull", {"V_drop": VariableSpec("V", 5.0 + i), "I_b1": VariableSpec("A", 0.005), "R_pull": VariableSpec("kOhm", 1.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        probs.append(UnseenProblem(f"U240-EL-N{i:02d}", "electrical_circuits", "numeric_error", "V_src = I_b1 * R_1", {"V_src": VariableSpec("V", 12.0 * (1.2 + 0.1 * i)), "I_b1": VariableSpec("A", 0.04), "R_1": VariableSpec("Ohm", 300.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-EL-L{i:02d}", "electrical_circuits", "domain_law", "V_drop = I_b1 * R_1", {"V_drop": VariableSpec("V", -0.02 * (50.0 + i * 20)), "I_b1": VariableSpec("A", 0.02), "R_1": VariableSpec("Ohm", -(50.0 + i * 20))}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-EL-L{i:02d}", "electrical_circuits", "domain_law", "V_node = I_b1 * R_1", {"V_node": VariableSpec("V", 6.0), "I_b1": VariableSpec("A", 0.02), "I_b2": VariableSpec("A", 0.01), "I_total": VariableSpec("A", 0.04 + 0.005 * i), "R_1": VariableSpec("Ohm", 300.0)}, "ERROR_DETECTED", True))

    for i in range(1, 9):
        if i % 2 == 1:
            i1, i2, v1, v2 = 0.2 + i * 0.02, 0.1 + i * 0.01, 12.0, 5.0
            probs.append(UnseenProblem(
                f"U240-EL-A{i:02d}", "electrical_circuits", "ast_role_swap",
                "P_tot = I_b2 * V_b1 + I_b1 * V_b2",
                {"P_tot": VariableSpec("W", i2 * v1 + i1 * v2), "I_b1": VariableSpec("A", i1), "I_b2": VariableSpec("A", i2), "V_b1": VariableSpec("V", v1), "V_b2": VariableSpec("V", v2)},
                "ERROR_DETECTED", True,
                role_bindings=[("b1", "current", "I_b1", "A", i1), ("b2", "current", "I_b2", "A", i2), ("b1", "voltage", "V_b1", "V", v1), ("b2", "voltage", "V_b2", "V", v2)],
                role_slot_constraints=[RoleSlotConstraint("b1", "current", position="paired_with", partner_role=("b1", "voltage")), RoleSlotConstraint("b2", "current", position="paired_with", partner_role=("b2", "voltage"))],
            ))
        else:
            vin, vout = 12.0 + i, 5.0
            probs.append(UnseenProblem(
                f"U240-EL-A{i:02d}", "electrical_circuits", "ast_role_swap",
                "V_drop = V_out - V_in",
                {"V_drop": VariableSpec("V", vout - vin), "V_in": VariableSpec("V", vin), "V_out": VariableSpec("V", vout)},
                "ERROR_DETECTED", True,
                role_bindings=[("src", "in", "V_in", "V", vin), ("load", "out", "V_out", "V", vout)],
                role_slot_constraints=[RoleSlotConstraint("src", "in", position="positive_term"), RoleSlotConstraint("load", "out", position="negative_term")],
            ))

    el_zero_num = [
        ("V = 2 * I * R", {"V": VariableSpec("V"), "I": VariableSpec("A"), "R": VariableSpec("Ohm")}, "ohms_law"),
        ("P = (1/2) * I^2 * R", {"P": VariableSpec("W"), "I": VariableSpec("A"), "R": VariableSpec("Ohm")}, "joule_power"),
        ("V_out = V_in * R2 / (R1 - R2)", {"V_out": VariableSpec("V"), "V_in": VariableSpec("V"), "R1": VariableSpec("Ohm"), "R2": VariableSpec("Ohm")}, "voltage_divider"),
        ("I_total = I_b1 - I_b2", {"I_total": VariableSpec("A"), "I_b1": VariableSpec("A"), "I_b2": VariableSpec("A")}, "kcl_two_branch"),
        ("P = 3 * V^2 / R", {"P": VariableSpec("W"), "V": VariableSpec("V"), "R": VariableSpec("Ohm")}, "resistive_power_v"),
        ("V = I * R + V_extra", {"V": VariableSpec("V"), "I": VariableSpec("A"), "R": VariableSpec("Ohm"), "V_extra": VariableSpec("V")}, "ohms_law"),
    ]
    for i, (eq, vs, law) in enumerate(el_zero_num, 1):
        probs.append(UnseenProblem(f"U240-EL-Z{i:02d}", "electrical_circuits", "zero_num_law", eq, vs, "ERROR_DETECTED", True, governing_law=law))

    probs.extend([
        UnseenProblem("U240-EL-B01", "electrical_circuits", "honest_boundary", "P_rated = 1.25 * V_src * I_b1", {"P_rated": VariableSpec("W", 3.0), "V_src": VariableSpec("V", 12.0), "I_b1": VariableSpec("A", 0.2)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-EL-B02", "electrical_circuits", "honest_boundary", "P_rated = 1.55 * I_b1^2 * R_1", {"P_rated": VariableSpec("W", 1.55 * 0.04 * 100.0), "I_b1": VariableSpec("A", 0.2), "R_1": VariableSpec("Ohm", 100.0)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-EL-B03", "electrical_circuits", "honest_boundary", "I_line = V_src / Z_unk", {"I_line": VariableSpec("A"), "V_src": VariableSpec("V")}, "MISSING_DEFINITIONS", True),
        UnseenProblem("U240-EL-B04", "electrical_circuits", "honest_boundary", "q_charge = integrate(I_b1, t_sec)", {"q_charge": VariableSpec("C"), "I_b1": VariableSpec("A"), "t_sec": VariableSpec("s")}, "UNSUPPORTED_EXPRESSION", True),
    ])

    # -------------------------------------------------------------------------
    # DOMAIN 4: FLUID SYSTEMS (60 problems)
    # -------------------------------------------------------------------------
    for i in range(1, 17):
        q_v = round(rng.uniform(0.015, 0.12), 4)
        v_f = round(rng.uniform(1.2, 5.5), 2)
        h_p = round(rng.uniform(8.0, 45.0), 1)
        eta = round(rng.uniform(0.62, 0.86), 2)
        if i % 4 == 1:
            d_p = math.sqrt(4.0 * q_v / (math.pi * v_f))
            probs.append(UnseenProblem(f"U240-FL-V{i:02d}", "fluid_systems", "valid", "D_pipe = sqrt(4 * Q_vol / (pi * v_flow))", {"D_pipe": VariableSpec("m", d_p), "Q_vol": VariableSpec("m^3/s", q_v), "v_flow": VariableSpec("m/s", v_f)}, "VERIFIED", False))
        elif i % 4 == 2:
            probs.append(UnseenProblem(f"U240-FL-V{i:02d}", "fluid_systems", "valid", "v_jet = sqrt(2 * g_acc * H_tank)", {"v_jet": VariableSpec("m/s", math.sqrt(2.0 * 9.81 * h_p)), "g_acc": VariableSpec("m/s^2", 9.81), "H_tank": VariableSpec("m", h_p)}, "VERIFIED", False))
        elif i % 4 == 3:
            hf = 0.02 * (60.0 / 0.15) * (v_f * v_f / (2.0 * 9.81))
            probs.append(UnseenProblem(f"U240-FL-V{i:02d}", "fluid_systems", "valid", "h_f = f_d * (L_pipe / D_pipe) * (v_1^2 / (2 * g_acc))", {"h_f": VariableSpec("m", hf), "f_d": VariableSpec("1", 0.02), "L_pipe": VariableSpec("m", 60.0), "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", v_f), "g_acc": VariableSpec("m/s^2", 9.81)}, "VERIFIED", False))
        else:
            ws = 1000.0 * 9.81 * q_v * h_p / eta
            probs.append(UnseenProblem(f"U240-FL-V{i:02d}", "fluid_systems", "valid", "W_shaft = rho * g_acc * Q_vol * H_pump / eta_pump", {"W_shaft": VariableSpec("W", ws), "rho": VariableSpec("kg/m^3", 1000.0), "g_acc": VariableSpec("m/s^2", 9.81), "Q_vol": VariableSpec("m^3/s", q_v), "H_pump": VariableSpec("m", h_p), "eta_pump": VariableSpec("1", eta)}, "VERIFIED", False))

    for i in range(1, 9):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-FL-D{i:02d}", "fluid_systems", "dim_error", "h_f = f_d * (L_pipe / D_pipe) * (v_1^2 / 2)", {"h_f": VariableSpec("m", 2.0 + i * 0.2), "f_d": VariableSpec("1", 0.02), "L_pipe": VariableSpec("m", 80.0), "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", 2.0)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-FL-D{i:02d}", "fluid_systems", "dim_error", "P_dyn = 0.5 * rho * v_1", {"P_dyn": VariableSpec("Pa", 1000.0 + i * 100), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            probs.append(UnseenProblem(f"U240-FL-S{i:02d}", "fluid_systems", "scale_gauge_affine", "P_dyn = 0.5 * rho * v_1^2", {"P_dyn": VariableSpec("kPa", 2.0 + i * 0.5), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-FL-S{i:02d}", "fluid_systems", "scale_gauge_affine", "W_hyd = rho * g_acc * Q_vol * H_pump", {"W_hyd": VariableSpec("kW", 9.81 + i), "rho": VariableSpec("kg/m^3", 1000.0), "g_acc": VariableSpec("m/s^2", 9.81), "Q_vol": VariableSpec("m^3/s", 0.04), "H_pump": VariableSpec("m", 25.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        probs.append(UnseenProblem(f"U240-FL-N{i:02d}", "fluid_systems", "numeric_error", "Q_vol = A_pipe * v_1", {"Q_vol": VariableSpec("m^3/s", 0.05 * (1.2 + 0.1 * i)), "A_pipe": VariableSpec("m^2", 0.025), "v_1": VariableSpec("m/s", 2.0)}, "ERROR_DETECTED", True))

    for i in range(1, 7):
        if i % 2 == 1:
            eta_bad = round(1.08 + 0.05 * i, 2)
            probs.append(UnseenProblem(f"U240-FL-L{i:02d}", "fluid_systems", "domain_law", "W_shaft = rho * g_acc * Q_vol * H_pump / eta_pump", {"W_shaft": VariableSpec("W", 1000.0 * 9.81 * 0.04 * 25.0 / eta_bad), "rho": VariableSpec("kg/m^3", 1000.0), "g_acc": VariableSpec("m/s^2", 9.81), "Q_vol": VariableSpec("m^3/s", 0.04), "H_pump": VariableSpec("m", 25.0), "eta_pump": VariableSpec("1", eta_bad)}, "ERROR_DETECTED", True))
        else:
            probs.append(UnseenProblem(f"U240-FL-L{i:02d}", "fluid_systems", "domain_law", "P_hyd = rho * g_acc * H_tank", {"P_hyd": VariableSpec("Pa", -9810.0 * (4.0 + i)), "rho": VariableSpec("kg/m^3", -1000.0), "g_acc": VariableSpec("m/s^2", 9.81), "H_tank": VariableSpec("m", 4.0 + i)}, "ERROR_DETECTED", True))

    for i in range(1, 9):
        if i % 2 == 1:
            a1, a2, v1, v2 = 0.04, 0.02, 2.0 + i * 0.1, 4.0 + i * 0.2
            probs.append(UnseenProblem(
                f"U240-FL-A{i:02d}", "fluid_systems", "ast_role_swap",
                "Q_check = A_1 * v_2 - A_2 * v_1",
                {"Q_check": VariableSpec("m^3/s", a1 * v2 - a2 * v1), "A_1": VariableSpec("m^2", a1), "A_2": VariableSpec("m^2", a2), "v_1": VariableSpec("m/s", v1), "v_2": VariableSpec("m/s", v2)},
                "ERROR_DETECTED", True,
                role_bindings=[("s1", "area", "A_1", "m^2", a1), ("s2", "area", "A_2", "m^2", a2), ("s1", "vel", "v_1", "m/s", v1), ("s2", "vel", "v_2", "m/s", v2)],
                role_slot_constraints=[RoleSlotConstraint("s1", "area", position="paired_with", partner_role=("s1", "vel")), RoleSlotConstraint("s2", "area", position="paired_with", partner_role=("s2", "vel"))],
            ))
        else:
            ps, pd = 140000.0, 400000.0 + i * 10000.0
            probs.append(UnseenProblem(
                f"U240-FL-A{i:02d}", "fluid_systems", "ast_role_swap",
                "dP_pump = P_suc - P_dis",
                {"dP_pump": VariableSpec("Pa", ps - pd), "P_suc": VariableSpec("Pa", ps), "P_dis": VariableSpec("Pa", pd)},
                "ERROR_DETECTED", True,
                role_bindings=[("dis", "p", "P_dis", "Pa", pd), ("suc", "p", "P_suc", "Pa", ps)],
                role_slot_constraints=[RoleSlotConstraint("dis", "p", position="positive_term"), RoleSlotConstraint("suc", "p", position="negative_term")],
            ))

    fl_zero_num = [
        ("P_dyn = rho * v^2", {"P_dyn": VariableSpec("Pa"), "rho": VariableSpec("kg/m^3"), "v": VariableSpec("m/s")}, "dynamic_pressure"),
        ("P_1 + rho * g * z_1 = P_2 + rho * g * z_2", {"P_1": VariableSpec("Pa"), "P_2": VariableSpec("Pa"), "rho": VariableSpec("kg/m^3"), "g": VariableSpec("m/s^2"), "z_1": VariableSpec("m"), "z_2": VariableSpec("m")}, "bernoulli_steady"),
        ("h_f = f_d * (L_pipe / D_pipe) * (v^2 / g)", {"h_f": VariableSpec("m"), "f_d": VariableSpec("1"), "L_pipe": VariableSpec("m"), "D_pipe": VariableSpec("m"), "v": VariableSpec("m/s"), "g": VariableSpec("m/s^2")}, "darcy_weisbach"),
        ("v_jet = sqrt(g * H)", {"v_jet": VariableSpec("m/s"), "g": VariableSpec("m/s^2"), "H": VariableSpec("m")}, "torricelli_velocity"),
        ("P_1 + (1/2) * rho * v_1^2 - rho * g * z_1 = P_2 + (1/2) * rho * v_2^2 + rho * g * z_2", {"P_1": VariableSpec("Pa"), "P_2": VariableSpec("Pa"), "rho": VariableSpec("kg/m^3"), "v_1": VariableSpec("m/s"), "v_2": VariableSpec("m/s"), "g": VariableSpec("m/s^2"), "z_1": VariableSpec("m"), "z_2": VariableSpec("m")}, "bernoulli_steady"),
        ("W_shaft = 2 * rho * g * Q_vol * H_pump / eta_pump", {"W_shaft": VariableSpec("W"), "rho": VariableSpec("kg/m^3"), "g": VariableSpec("m/s^2"), "Q_vol": VariableSpec("m^3/s"), "H_pump": VariableSpec("m"), "eta_pump": VariableSpec("1")}, "pump_shaft_power"),
    ]
    for i, (eq, vs, law) in enumerate(fl_zero_num, 1):
        probs.append(UnseenProblem(f"U240-FL-Z{i:02d}", "fluid_systems", "zero_num_law", eq, vs, "ERROR_DETECTED", True, governing_law=law))

    probs.extend([
        UnseenProblem("U240-FL-B01", "fluid_systems", "honest_boundary", "h_tot = 1.18 * f_d * (L_pipe / D_pipe) * (v_1^2 / (2 * g_acc))", {"h_tot": VariableSpec("m", 1.18 * 0.02 * (80.0 / 0.15) * (4.0 / (2.0 * 9.81))), "f_d": VariableSpec("1", 0.02), "L_pipe": VariableSpec("m", 80.0), "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", 2.0), "g_acc": VariableSpec("m/s^2", 9.81)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-FL-B02", "fluid_systems", "honest_boundary", "P_loss = 1.44 * 0.5 * rho * v_1^2", {"P_loss": VariableSpec("Pa", 1.44 * 2000.0), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)}, "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False),
        UnseenProblem("U240-FL-B03", "fluid_systems", "honest_boundary", "h_minor = K_unk * v_1^2 / (2 * g_acc)", {"h_minor": VariableSpec("m"), "v_1": VariableSpec("m/s"), "g_acc": VariableSpec("m/s^2")}, "MISSING_DEFINITIONS", True),
        UnseenProblem("U240-FL-B04", "fluid_systems", "honest_boundary", "Q_vol = integrate(v_prof * r_rad, r_rad)", {"Q_vol": VariableSpec("m^3/s"), "v_prof": VariableSpec("m/s"), "r_rad": VariableSpec("m")}, "UNSUPPORTED_EXPRESSION", True),
    ])

    assert len(probs) == 240, f"Expected 240 problems, got {len(probs)}"
    return probs


# Import SymPy CAS helper from independent_cross_domain_and_baseline_benchmark for fair parity
from benchmarks.independent_cross_domain_and_baseline_benchmark import (  # noqa: E402
    _sympy_expr_dim_and_val,
)


def _run_integer_si(p: UnseenProblem) -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        overrides = {sym: DimVec(tuple(int(e) for e in parse_unit(spec.unit).dims.exp)) for sym, spec in p.variables.items()}
        res = verify_equation(p.equation, overrides=overrides)
        st = "VERIFIED" if res.valid else "ERROR_DETECTED"
        fb = "" if res.valid else "; ".join(res.errors)
    except Exception as exc:
        st, fb = "ERROR_DETECTED", str(exc)
    return st, (time.perf_counter() - t0) * 1000.0, fb


def _run_sympy_cas(p: UnseenProblem) -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        cleaned = p.equation.replace("^", "**")
        if any(w in cleaned for w in ("integrate(", "diff(")):
            return "UNSUPPORTED_EXPRESSION", (time.perf_counter() - t0) * 1000.0, "Unsupported calculus"
        if "=" not in cleaned:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, "Missing '='"
        lhs_s, rhs_s = cleaned.split("=", 1)
        locals_map = {k: sp.Symbol(k) for k in p.variables.keys()}
        locals_map.update({"ln": sp.log, "sqrt": sp.sqrt, "pi": sp.pi})
        lhs = sp.sympify(lhs_s, locals=locals_map)
        rhs = sp.sympify(rhs_s, locals=locals_map)
        dim_map = {k: tuple(sp.Rational(e.numerator, e.denominator) for e in parse_unit(s.unit).dims.exp) for k, s in p.variables.items()}
        val_map = {k: s.value for k, s in p.variables.items()}
        dl, vl, el = _sympy_expr_dim_and_val(lhs, dim_map, val_map)
        dr, vr, er = _sympy_expr_dim_and_val(rhs, dim_map, val_map)
        for err in (el, er):
            if err:
                if err.startswith("MISSING_DEFINITIONS"):
                    return "MISSING_DEFINITIONS", (time.perf_counter() - t0) * 1000.0, err
                if err == "UNSUPPORTED_EXPRESSION":
                    return "UNSUPPORTED_EXPRESSION", (time.perf_counter() - t0) * 1000.0, err
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, err
        if dl != dr:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, "Dimension mismatch"
        if vl is not None and vr is not None:
            rel = abs(vl - vr) / max(abs(vl), abs(vr), 1e-12)
            if rel > 1e-3:
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, f"Numeric mismatch {rel:.2%}"
        return "VERIFIED", (time.perf_counter() - t0) * 1000.0, ""
    except Exception as exc:
        return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, str(exc)


def _run_role_set_plus_7d_si(p: UnseenProblem) -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    an = analyze_expression(p.equation, p.variables)
    if an.status in ("MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION"):
        return an.status, (time.perf_counter() - t0) * 1000.0, "; ".join(an.errors)
    if an.status != "OK":
        return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, "; ".join(an.errors)
    if an.lhs_value_si is not None and an.rhs_value_si is not None:
        rel = abs(an.lhs_value_si - an.rhs_value_si) / max(abs(an.lhs_value_si), abs(an.rhs_value_si), 1e-12)
        if rel > 1e-3:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, "Numeric mismatch"
    if p.role_bindings and p.role_slot_constraints:
        rdict = {(c, r): s for c, r, s, _, _ in p.role_bindings}
        used = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", p.equation))
        for slot in p.role_slot_constraints:
            req = rdict.get((slot.component, slot.role))
            if req and req not in used:
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0, f"Missing {req}"
    return "VERIFIED", (time.perf_counter() - t0) * 1000.0, ""


def _run_conventional_ast_dict_plus_all_rules(p: UnseenProblem) -> Tuple[str, float, str]:
    """Isolation baseline: IDENTICAL 7D SI + domain laws + Stage 5 governing laws +
    IDENTICAL AST role-tree checks backed by a plain Python dict (NO Clifford Cl(N,0) multivector)."""
    t0 = time.perf_counter()
    # Evaluate Stages 1-4 + Stage 5 without constructing Clifford Cl(N,0) superposition
    rep = verify_engineering_answer(
        p.equation,
        p.variables,
        assumptions=dict(p.assumptions),
        domain=p.domain,
        governing_law=p.governing_law,
        law_symbol_map=p.law_symbol_map,
    )
    st, fb = rep.status, rep.llm_feedback
    # Apply identical AST role-tree check via plain Python dict (no Clifford blades)
    if p.role_bindings and p.role_slot_constraints:
        from orthog_physguard.role_binding import (
            _collect_ast_symbols,
            _extract_num_den_factors,
            _extract_product_clusters,
            _extract_signed_additive_terms,
            _parse_equation_sides_ast,
        )
        rdict = {(c, r): s for c, r, s, _, _ in p.role_bindings}
        lhs_t, rhs_t, perr = _parse_equation_sides_ast(p.equation)
        if perr is None:
            lhs_s, rhs_s = _collect_ast_symbols(lhs_t), _collect_ast_symbols(rhs_t)
            r_num, r_den = _extract_num_den_factors(rhs_t) if rhs_t is not None else (set(), set())
            r_terms = _extract_signed_additive_terms(rhs_t) if rhs_t is not None else []
            clusters = (_extract_product_clusters(lhs_t) if lhs_t is not None else []) + (_extract_product_clusters(rhs_t) if rhs_t is not None else [])
            errs: List[str] = []
            for slot in p.role_slot_constraints:
                sym = rdict.get((slot.component, slot.role))
                pos = slot.position.lower()
                if not sym:
                    continue
                if pos == "numerator" and (sym not in r_num or sym in r_den):
                    errs.append(f"AST numerator swap: {sym}")
                elif pos == "denominator" and sym not in r_den:
                    errs.append(f"AST denominator swap: {sym}")
                elif pos == "paired_with" and slot.partner_role:
                    psym = rdict.get(slot.partner_role)
                    if psym and not any((sym in cl and psym in cl) for cl in clusters):
                        errs.append(f"AST pairing swap: {sym} with {psym}")
                elif pos in ("positive_term", "negative_term"):
                    ws = 1 if pos == "positive_term" else -1
                    if not any((sg == ws and sym in _collect_ast_symbols(t)) for sg, t in r_terms):
                        errs.append(f"AST sign swap: {sym}")
            if errs:
                st = "ERROR_DETECTED"
                fb = "; ".join(errs)
    return st, (time.perf_counter() - t0) * 1000.0, fb


def _run_orthog_physguard_complete(p: UnseenProblem) -> Tuple[str, float, str]:
    t0 = time.perf_counter()
    assump = dict(p.assumptions)
    st = _build_store(p.role_bindings)
    if st is not None:
        assump["orthogonal_store"] = st
    rep = verify_engineering_answer(
        p.equation,
        p.variables,
        assumptions=assump,
        domain=p.domain,
        role_slot_constraints=p.role_slot_constraints or None,
        governing_law=p.governing_law,
        law_symbol_map=p.law_symbol_map,
    )
    return rep.status, (time.perf_counter() - t0) * 1000.0, rep.llm_feedback


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="240-Problem Previously Unseen Cross-Domain Benchmark")
    parser.add_argument(
        "--save",
        type=str,
        default=str(ROOT / "benchmarks" / "results" / "unseen_240_benchmark.json"),
    )
    args = parser.parse_args()

    probs = generate_240_unseen_problems(seed=20261224)
    defective_total = sum(1 for p in probs if p.is_defective)
    valid_total = sum(1 for p in probs if p.category == "valid")
    ast_total = sum(1 for p in probs if p.category == "ast_role_swap")
    zlaw_total = sum(1 for p in probs if p.category == "zero_num_law")

    # Frontier LLM reference pricing for transparent retry-loop cost accounting
    # ($3.00 / 1M input tokens, $15.00 / 1M output tokens — typical frontier Claude/GPT tier)
    INPUT_USD_PER_M = 3.0
    OUTPUT_USD_PER_M = 15.0
    BASE_PROMPT_TOKENS = 180
    BASE_ANSWER_TOKENS = 65
    RETRY_ANSWER_TOKENS = 55

    methods = {
        "1_unverified_llm_output": lambda p: ("VERIFIED", 0.0, ""),
        "2_integer_si_checker": _run_integer_si,
        "3_sympy_cas_baseline": _run_sympy_cas,
        "4_role_set_dict_plus_7d_si": _run_role_set_plus_7d_si,
        "5_conventional_ast_dict_plus_all_rules": _run_conventional_ast_dict_plus_all_rules,
        "6_orthog_physguard_complete": _run_orthog_physguard_complete,
    }

    results: Dict[str, Any] = {}
    for mname, fn in methods.items():
        # Warm-up 4 cases
        for p in probs[:4]:
            fn(p)
        exact = 0
        missed = 0
        false_rej = 0
        unresolved = 0
        ast_caught = 0
        zlaw_caught = 0
        lats: List[float] = []
        extra_in_toks = 0
        extra_out_toks = 0
        retry_calls = 0

        for p in probs:
            st, ms, fb = fn(p)
            lats.append(ms)
            if st == p.expected_status:
                exact += 1
            if p.is_defective and st == "VERIFIED":
                missed += 1
            if p.category == "valid" and st != "VERIFIED":
                false_rej += 1
            if st in ("DIMENSIONALLY_CONSISTENT_UNVERIFIED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION"):
                unresolved += 1
            if p.category == "ast_role_swap" and st == "ERROR_DETECTED":
                ast_caught += 1
            if p.category == "zero_num_law" and st == "ERROR_DETECTED":
                zlaw_caught += 1
            # Retry token accounting when verifier catches an error and sends feedback to LLM
            if st == "ERROR_DETECTED":
                retry_calls += 1
                extra_in_toks += BASE_PROMPT_TOKENS + BASE_ANSWER_TOKENS + _estimate_tokens(fb)
                extra_out_toks += RETRY_ANSWER_TOKENS

        lats.sort()
        total_in_toks = len(probs) * BASE_PROMPT_TOKENS + extra_in_toks
        total_out_toks = len(probs) * BASE_ANSWER_TOKENS + extra_out_toks
        total_cost_usd = (total_in_toks / 1e6) * INPUT_USD_PER_M + (total_out_toks / 1e6) * OUTPUT_USD_PER_M
        extra_cost_usd = (extra_in_toks / 1e6) * INPUT_USD_PER_M + (extra_out_toks / 1e6) * OUTPUT_USD_PER_M

        results[mname] = {
            "exact_matches": f"{exact}/{len(probs)}",
            "exact_accuracy_pct": round(100.0 * exact / len(probs), 2),
            "missed_errors": missed,
            "defective_total": defective_total,
            "error_recall_pct": round(100.0 * (defective_total - missed) / defective_total, 2),
            "false_rejections": false_rej,
            "false_rejection_rate_pct": round(100.0 * false_rej / valid_total, 2),
            "unresolved_cases": unresolved,
            "both_vars_ast_swaps_caught": f"{ast_caught}/{ast_total}",
            "zero_numeric_law_defects_caught": f"{zlaw_caught}/{zlaw_total}",
            "p50_latency_ms": round(lats[len(lats) // 2], 4),
            "p95_latency_ms": round(lats[int(0.95 * (len(lats) - 1))], 4),
            "mean_latency_ms": round(statistics.mean(lats), 4),
            "retry_llm_calls_triggered": retry_calls,
            "est_total_tokens_240_problems": total_in_toks + total_out_toks,
            "est_extra_retry_tokens_per_problem": round((extra_in_toks + extra_out_toks) / len(probs), 1),
            "est_total_api_cost_usd_240_problems": round(total_cost_usd, 4),
            "est_extra_verification_cost_per_problem_usd": round(extra_cost_usd / len(probs), 5),
        }

    report = {
        "benchmark": "unseen_240_cross_domain_benchmark",
        "seed": 20261224,
        "n_problems": len(probs),
        "domains": 4,
        "problems_per_domain": 60,
        "software_versions": {
            "python": platform.python_version(),
            "orthog_physguard": opg.__version__,
            "sympy": sp.__version__,
        },
        "token_cost_model_assumptions": {
            "pricing_reference": "$3.00 / 1M input tokens, $15.00 / 1M output tokens (frontier hosted LLM reference)",
            "base_prompt_tokens": BASE_PROMPT_TOKENS,
            "base_answer_tokens": BASE_ANSWER_TOKENS,
            "retry_answer_tokens": RETRY_ANSWER_TOKENS,
            "note": "Verifier itself runs locally at $0.00 API cost; extra token cost reflects 1-retry LLM revision calls triggered on caught defects.",
        },
        "methods": results,
    }

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== N=240 PREVIOUSLY UNSEEN 4-DOMAIN BENCHMARK (5-WAY COMPARISON) ===")
    for m, d in results.items():
        print(
            f"  {m:30s} acc={d['exact_matches']:>7s} ({d['exact_accuracy_pct']:5.1f}%)  "
            f"missed={d['missed_errors']:>3d}/{d['defective_total']}  false_rej={d['false_rejections']}  "
            f"unres={d['unresolved_cases']:>2d}  ast={d['both_vars_ast_swaps_caught']:>5s}  "
            f"zlaw={d['zero_numeric_law_defects_caught']:>5s}  p50={d['p50_latency_ms']:6.3f}ms  "
            f"extra_cost=${d['est_extra_verification_cost_per_problem_usd']:.5f}/prob"
        )
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
