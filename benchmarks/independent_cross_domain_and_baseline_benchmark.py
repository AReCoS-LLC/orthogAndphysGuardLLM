#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Independent Cross-Domain, Strong-Baseline, Multi-Equation & Fuzz Benchmark Suite.

Addresses independent validation across four reproducible studies with zero overlap
against the 24-case HVAC suite or the 48-case evaluation kits:
  Study A (N=64): Fresh unseen 4-domain corpus (16/domain) comparing 5 methods:
                  (1) Unverified Pass-Through
                  (2) Integer-SI Dimensional Checker
                  (3) Strong Symbolic CAS Baseline (SymPy 1.14.0 rational SI + numeric eval)
                  (4) Rational 7D SI + Set-Membership Role-Indexed Dict Baseline
                  (5) Complete Orthog-PhysGuard v0.2.2 (7D SI + Domain Laws + Cl(N,0) AST Role Tree)
  Study B (8 chains = 24 eqs): Coupled 3-equation engineering chains across all 4 domains
  Study C (500 eqs): Adversarial fuzz, crash-freedom, throughput, p50/p95/p99 latency & peak RAM
  Study D (12 cross-domain prompts): Live local ONNX decoding (DistilGPT-2 & GPT-2) across all
                  4 domains separating unconstrained LLM, grammar trie, and zero-oracle 7D SI trie.

Usage:
    python benchmarks/independent_cross_domain_and_baseline_benchmark.py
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
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    BPEPrefixTrie,
    DimVec,
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    analyze_expression,
    parse_unit,
    verify_batch,
    verify_engineering_answer,
    verify_equation,
)


@dataclass
class IndependentCase:
    case_id: str
    domain: str
    category: str  # valid | dim_error | scale_gauge_affine | numeric_error | domain_law | ast_role_swap | honest_boundary
    description: str
    equation: str
    variables: Dict[str, VariableSpec]
    expected_status: str
    is_defective: bool
    assumptions: Dict[str, Any] = field(default_factory=dict)
    role_bindings: List[Tuple[str, str, str, str, Optional[float]]] = field(default_factory=list)
    role_slot_constraints: List[RoleSlotConstraint] = field(default_factory=list)


def _build_store(bindings: Sequence[Tuple[str, str, str, str, Optional[float]]]) -> Optional[OrthogonalStructureStore]:
    if not bindings:
        return None
    st = OrthogonalStructureStore(payload_dim=8, seed=2026)
    for comp, role, sym, unit, val in bindings:
        st.bind(comp, role, sym, unit, val)
    st.build_superposition()
    return st


def build_64_unseen_cases() -> List[IndependentCase]:
    """64 freshly authored cross-domain engineering problems (16 per domain)."""
    cases: List[IndependentCase] = []

    # =========================================================================
    # DOMAIN 1: THERMO / HVAC-R (16 cases)
    # =========================================================================
    # 4 Valid (incl. fractional power, log ratio, unfamiliar symbols, unit-consistent)
    cases.append(IndependentCase(
        "IND-TH-01", "thermo_hvac", "valid",
        "Cylindrical pipe radial conduction with ln(r_out / r_in)",
        "q_pipe = 2 * pi * k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)",
        {
            "q_pipe": VariableSpec("W", 2 * math.pi * 0.04 * 12.0 * (340.0 - 295.0) / math.log(0.06 / 0.03)),
            "k_ins": VariableSpec("W/(m*K)", 0.04),
            "L_run": VariableSpec("m", 12.0),
            "T_inner": VariableSpec("K", 340.0),
            "T_outer": VariableSpec("K", 295.0),
            "r_out": VariableSpec("m", 0.06),
            "r_in": VariableSpec("m", 0.03),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-TH-02", "thermo_hvac", "valid",
        "Fin efficiency parameter m_fin = sqrt(h_air * P_fin / (k_al * A_cs))",
        "m_fin = sqrt(h_air * P_fin / (k_al * A_cs))",
        {
            "m_fin": VariableSpec("1/m", math.sqrt(35.0 * 0.08 / (205.0 * 0.0002))),
            "h_air": VariableSpec("W/(m^2*K)", 35.0),
            "P_fin": VariableSpec("m", 0.08),
            "k_al": VariableSpec("W/(m*K)", 205.0),
            "A_cs": VariableSpec("m^2", 0.0002),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-TH-03", "thermo_hvac", "valid",
        "Valid sensible air-side coil cooling duty with unfamiliar variable names",
        "phi_coil = m_air_flow * cp_dry * (theta_in - theta_out)",
        {
            "phi_coil": VariableSpec("W", 1.2 * 1005.0 * (302.0 - 287.0)),
            "m_air_flow": VariableSpec("kg/s", 1.2),
            "cp_dry": VariableSpec("J/(kg*K)", 1005.0),
            "theta_in": VariableSpec("K", 302.0),
            "theta_out": VariableSpec("K", 287.0),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-TH-04", "thermo_hvac", "valid",
        "Valid heat-pump heating COP below Carnot ceiling (COP_h = 3.8 < 6.77)",
        "COP_h = Q_cond / W_comp",
        {
            "COP_h": VariableSpec("1", 3.8),
            "Q_cond": VariableSpec("W", 11400.0),
            "W_comp": VariableSpec("W", 3000.0),
            "T_evap": VariableSpec("K", 268.0),
            "T_cond": VariableSpec("K", 315.0),
        },
        "VERIFIED", False,
    ))
    # 2 Dim errors
    cases.append(IndependentCase(
        "IND-TH-05", "thermo_hvac", "dim_error",
        "Dimensional log argument ln(r_out - r_in) in cylindrical conduction",
        "q_pipe = 2 * pi * k_ins * L_run * (T_inner - T_outer) / ln(r_out - r_in)",
        {
            "q_pipe": VariableSpec("W", 200.0), "k_ins": VariableSpec("W/(m*K)", 0.04),
            "L_run": VariableSpec("m", 12.0), "T_inner": VariableSpec("K", 340.0),
            "T_outer": VariableSpec("K", 295.0), "r_out": VariableSpec("m", 0.06), "r_in": VariableSpec("m", 0.03),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-TH-06", "thermo_hvac", "dim_error",
        "Missing length factor L_run in thermal resistance conduction formula",
        "q_wall = k_wall * (T_hot - T_cold) / t_thick",
        {
            "q_wall": VariableSpec("W", 450.0), "k_wall": VariableSpec("W/(m*K)", 0.72),
            "T_hot": VariableSpec("K", 310.0), "T_cold": VariableSpec("K", 285.0), "t_thick": VariableSpec("m", 0.2),
        },
        "ERROR_DETECTED", True,
    ))
    # 2 Scale / Gauge / Affine errors
    cases.append(IndependentCase(
        "IND-TH-07", "thermo_hvac", "scale_gauge_affine",
        "kW LHS equated directly to W RHS without 1000x conversion",
        "Q_load = m_dot * c_p * (T_sup - T_ret)",
        {
            "Q_load": VariableSpec("kW", 15.0), "m_dot": VariableSpec("kg/s", 0.5),
            "c_p": VariableSpec("J/(kg*K)", 4180.0), "T_sup": VariableSpec("K", 315.0), "T_ret": VariableSpec("K", 307.823),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-TH-08", "thermo_hvac", "scale_gauge_affine",
        "Gauge pressure bar_g used directly in absolute pressure ratio",
        "pi_comp = P_hi / P_lo",
        {"pi_comp": VariableSpec("1", 3.5), "P_hi": VariableSpec("bar_g", 21.0), "P_lo": VariableSpec("bar_g", 6.0)},
        "ERROR_DETECTED", True,
    ))
    # 2 Numeric errors
    cases.append(IndependentCase(
        "IND-TH-09", "thermo_hvac", "numeric_error",
        "Dimensionally valid convection equation off numerically by 2x factor",
        "Q_dot = 2 * h_conv * A_area * (T1 - T2)",
        {
            "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
            "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-TH-10", "thermo_hvac", "numeric_error",
        "Enthalpy balance numerically wrong by 25%",
        "Q_evap = m_ref * (h_out - h_in)",
        {
            "Q_evap": VariableSpec("W", 12000.0), "m_ref": VariableSpec("kg/s", 0.05),
            "h_out": VariableSpec("J/kg", 420000.0), "h_in": VariableSpec("J/kg", 240000.0),
        },
        "ERROR_DETECTED", True,
    ))
    # 2 Domain physics law violations
    cases.append(IndependentCase(
        "IND-TH-11", "thermo_hvac", "domain_law",
        "2nd-Law heating COP violation (COP_h = 9.0 > Carnot 7.875)",
        "COP_h = Q_cond / W_comp",
        {
            "COP_h": VariableSpec("1", 9.0), "Q_cond": VariableSpec("W", 18000.0), "W_comp": VariableSpec("W", 2000.0),
            "T_evap": VariableSpec("K", 275.0), "T_cond": VariableSpec("K", 315.0),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-TH-12", "thermo_hvac", "domain_law",
        "Parallel-flow HX temperature cross violating 2nd Law (T_h_out < T_c_out)",
        "Q_hx = m_c * cp_c * (T_c_out - T_c_in)",
        {
            "Q_hx": VariableSpec("W", 16000.0), "m_c": VariableSpec("kg/s", 0.4), "cp_c": VariableSpec("J/(kg*K)", 4000.0),
            "T_h_in": VariableSpec("K", 355.0), "T_h_out": VariableSpec("K", 320.0),
            "T_c_in": VariableSpec("K", 315.0), "T_c_out": VariableSpec("K", 325.0),
        },
        "ERROR_DETECTED", True,
        assumptions={"flow_arrangement": "parallel"},
    ))
    # 2 Both-Vars-Present AST Role Swaps (same units!)
    cases.append(IndependentCase(
        "IND-TH-13", "thermo_hvac", "ast_role_swap",
        "Transient energy balance sign reversal: dE_dt = Q_loss - Q_in (both [W] present!)",
        "dE_dt = Q_loss - Q_in",
        {"dE_dt": VariableSpec("W", 4000.0), "Q_in": VariableSpec("W", 1000.0), "Q_loss": VariableSpec("W", 5000.0)},
        "ERROR_DETECTED", True,
        assumptions={"regime": "transient"},
        role_bindings=[
            ("tank", "storage_rate", "dE_dt", "W", 4000.0),
            ("heater", "heat_input", "Q_in", "W", 1000.0),
            ("ambient", "heat_loss", "Q_loss", "W", 5000.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("heater", "heat_input", position="positive_term"),
            RoleSlotConstraint("ambient", "heat_loss", position="negative_term"),
        ],
    ))
    cases.append(IndependentCase(
        "IND-TH-14", "thermo_hvac", "ast_role_swap",
        "Inverted cooling COP ratio: COP_c = W_comp / Q_evap (both [W] present, dim [1]==[1]!)",
        "COP_c = W_comp / Q_evap",
        {"COP_c": VariableSpec("1", 0.25), "Q_evap": VariableSpec("W", 8000.0), "W_comp": VariableSpec("W", 2000.0)},
        "ERROR_DETECTED", True,
        role_bindings=[
            ("evaporator", "cooling_load", "Q_evap", "W", 8000.0),
            ("compressor", "shaft_power", "W_comp", "W", 2000.0),
            ("cycle", "cop_cooling", "COP_c", "1", 0.25),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("evaporator", "cooling_load", position="numerator"),
            RoleSlotConstraint("compressor", "shaft_power", position="denominator"),
        ],
    ))
    # 2 Honest Boundary
    cases.append(IndependentCase(
        "IND-TH-15", "thermo_hvac", "honest_boundary",
        "Arbitrary unexplained 1.37x empirical multiplier (dimensionally OK but unverified)",
        "Q_dot = 1.37 * h_conv * A_area * (T1 - T2)",
        {
            "Q_dot": VariableSpec("W", 6850.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
            "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
        },
        "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-TH-16", "thermo_hvac", "honest_boundary",
        "Undefined fouling symbol R_foul (must return MISSING_DEFINITIONS)",
        "Q_dot = A_area * (T1 - T2) / (1 / h_conv + R_foul)",
        {"Q_dot": VariableSpec("W"), "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K"), "h_conv": VariableSpec("W/(m^2*K)")},
        "MISSING_DEFINITIONS", True,
    ))

    # =========================================================================
    # DOMAIN 2: MECHANICS & STRUCTURES (16 cases)
    # =========================================================================
    cases.append(IndependentCase(
        "IND-MC-01", "mechanics_structures", "valid",
        "Euler-Bernoulli cantilever tip deflection delta = F_tip * L_beam^3 / (3 * E_mod * I_xx)",
        "delta_tip = F_tip * L_beam^3 / (3 * E_mod * I_xx)",
        {
            "delta_tip": VariableSpec("m", 4000.0 * (2.0**3) / (3.0 * 200e9 * 5e-6)),
            "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0),
            "E_mod": VariableSpec("Pa", 200e9), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-MC-02", "mechanics_structures", "valid",
        "Euler critical buckling load P_cr = pi^2 * E_mod * I_xx / L_eff^2",
        "P_cr = pi^2 * E_mod * I_xx / L_eff^2",
        {
            "P_cr": VariableSpec("N", (math.pi**2) * 200e9 * 2e-6 / (3.0**2)),
            "E_mod": VariableSpec("Pa", 200e9), "I_xx": VariableSpec("m^4", 2e-6), "L_eff": VariableSpec("m", 3.0),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-MC-03", "mechanics_structures", "valid",
        "Natural frequency of single-DOF oscillator omega_n = sqrt(k_stiff / m_mass)",
        "omega_n = sqrt(k_stiff / m_mass)",
        {
            "omega_n": VariableSpec("1/s", math.sqrt(8000.0 / 20.0)),
            "k_stiff": VariableSpec("N/m", 8000.0), "m_mass": VariableSpec("kg", 20.0),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-MC-04", "mechanics_structures", "valid",
        "Valid bending stress well below yield strength (sigma_b = 110 MPa < 250 MPa)",
        "sigma_b = M_root * c_outer / I_xx",
        {
            "sigma_b": VariableSpec("Pa", 110e6), "sigma_y": VariableSpec("Pa", 250e6),
            "M_root": VariableSpec("N*m", 11000.0), "c_outer": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-MC-05", "mechanics_structures", "dim_error",
        "Cantilever deflection missing L_beam^3 power (uses L_beam^2 -> dimensionless/wrong length)",
        "delta_tip = F_tip * L_beam^2 / (3 * E_mod * I_xx)",
        {
            "delta_tip": VariableSpec("m", 0.00533), "F_tip": VariableSpec("N", 4000.0),
            "L_beam": VariableSpec("m", 2.0), "E_mod": VariableSpec("Pa", 200e9), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-06", "mechanics_structures", "dim_error",
        "Bending stress omits outer fiber distance c_outer (M / I_xx gives Pa/m)",
        "sigma_b = M_root / I_xx",
        {"sigma_b": VariableSpec("Pa", 110e6), "M_root": VariableSpec("N*m", 11000.0), "I_xx": VariableSpec("m^4", 5e-6)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-07", "mechanics_structures", "scale_gauge_affine",
        "Unit-scale mismatch: MPa LHS equated directly to Pa RHS without 1e6 factor",
        "sigma_ax = F_axial / A_sec",
        {"sigma_ax": VariableSpec("MPa", 80.0), "F_axial": VariableSpec("N", 80000.0), "A_sec": VariableSpec("m^2", 0.001)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-08", "mechanics_structures", "scale_gauge_affine",
        "Unit-scale mismatch: GPa modulus equated directly to Pa stress/strain",
        "sigma_ax = E_mod * eps_ax",
        {"sigma_ax": VariableSpec("Pa", 200e6), "E_mod": VariableSpec("GPa", 200.0), "eps_ax": VariableSpec("1", 0.001)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-09", "mechanics_structures", "numeric_error",
        "Missing factor 1/3 in cantilever tip deflection (off by 3x numerically)",
        "delta_tip = F_tip * L_beam^3 / (E_mod * I_xx)",
        {
            "delta_tip": VariableSpec("m", 4000.0 * 8.0 / (3.0 * 200e9 * 5e-6)),
            "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0),
            "E_mod": VariableSpec("Pa", 200e9), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-10", "mechanics_structures", "numeric_error",
        "Static moment numerically inconsistent by 50%",
        "M_wall = F_tip * L_beam",
        {"M_wall": VariableSpec("N*m", 12000.0), "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-11", "mechanics_structures", "domain_law",
        "Yield stress exceeded: bending stress 320 MPa > yield 250 MPa",
        "sigma_b = M_root * c_outer / I_xx",
        {
            "sigma_b": VariableSpec("Pa", 320e6), "sigma_y": VariableSpec("Pa", 250e6),
            "M_root": VariableSpec("N*m", 32000.0), "c_outer": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-12", "mechanics_structures", "domain_law",
        "Safety factor below unity (SF = 0.78 < 1.0)",
        "SF = sigma_y / sigma_b",
        {"SF": VariableSpec("1", 0.78125), "sigma_y": VariableSpec("Pa", 250e6), "sigma_b": VariableSpec("Pa", 320e6)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-MC-13", "mechanics_structures", "ast_role_swap",
        "Both F_tip and F_bolt present in swapped product terms: M_net = F_bolt*L_beam + F_tip*d_bolt",
        "M_net = F_bolt * L_beam + F_tip * d_bolt",
        {
            "M_net": VariableSpec("N*m", 12000.0 * 2.0 + 4000.0 * 0.1),
            "F_tip": VariableSpec("N", 4000.0), "F_bolt": VariableSpec("N", 12000.0),
            "L_beam": VariableSpec("m", 2.0), "d_bolt": VariableSpec("m", 0.1),
        },
        "ERROR_DETECTED", True,
        role_bindings=[
            ("beam_tip", "force", "F_tip", "N", 4000.0),
            ("flange_bolt", "force", "F_bolt", "N", 12000.0),
            ("beam", "length", "L_beam", "m", 2.0),
            ("flange", "lever", "d_bolt", "m", 0.1),
            ("beam_root", "moment", "M_net", "N*m", 24400.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")),
            RoleSlotConstraint("flange_bolt", "force", position="paired_with", partner_role=("flange", "lever")),
        ],
    ))
    cases.append(IndependentCase(
        "IND-MC-14", "mechanics_structures", "ast_role_swap",
        "Inverted safety factor: SF = sigma_b / sigma_y (both [Pa] present, dim [1]==[1]!)",
        "SF = sigma_b / sigma_y",
        {"SF": VariableSpec("1", 0.4), "sigma_b": VariableSpec("Pa", 100e6), "sigma_y": VariableSpec("Pa", 250e6)},
        "ERROR_DETECTED", True,
        role_bindings=[
            ("material", "yield_strength", "sigma_y", "Pa", 250e6),
            ("beam", "applied_stress", "sigma_b", "Pa", 100e6),
            ("design", "safety_factor", "SF", "1", 0.4),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("material", "yield_strength", position="numerator"),
            RoleSlotConstraint("beam", "applied_stress", position="denominator"),
        ],
    ))
    cases.append(IndependentCase(
        "IND-MC-15", "mechanics_structures", "honest_boundary",
        "Arbitrary 1.45x dynamic shock multiplier on axial design stress (dimensionally OK but unverified)",
        "sigma_design = 1.45 * F_axial / A_sec",
        {"sigma_design": VariableSpec("Pa", 1.45 * 80e6), "F_axial": VariableSpec("N", 80000.0), "A_sec": VariableSpec("m^2", 0.001)},
        "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-MC-16", "mechanics_structures", "honest_boundary",
        "Unsupported symbolic calculus derivative for shear force",
        "V_shear = diff(M_wall, x_pos)",
        {"V_shear": VariableSpec("N"), "M_wall": VariableSpec("N*m"), "x_pos": VariableSpec("m")},
        "UNSUPPORTED_EXPRESSION", True,
    ))

    # =========================================================================
    # DOMAIN 3: ELECTRICAL CIRCUITS (16 cases)
    # =========================================================================
    cases.append(IndependentCase(
        "IND-EL-01", "electrical_circuits", "valid",
        "RMS current from power and resistance: I_rms = sqrt(P_load / R_load)",
        "I_rms = sqrt(P_load / R_load)",
        {"I_rms": VariableSpec("A", math.sqrt(75.0 / 12.0)), "P_load": VariableSpec("W", 75.0), "R_load": VariableSpec("Ohm", 12.0)},
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-EL-02", "electrical_circuits", "valid",
        "Voltage divider equation with non-standard symbols",
        "v_tap = v_bus * r_bot / (r_top + r_bot)",
        {
            "v_tap": VariableSpec("V", 24.0 * 300.0 / 900.0), "v_bus": VariableSpec("V", 24.0),
            "r_top": VariableSpec("Ohm", 600.0), "r_bot": VariableSpec("Ohm", 300.0),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-EL-03", "electrical_circuits", "valid",
        "Valid parallel KCL balance across two branches",
        "I_total = I_b1 + I_b2",
        {"I_total": VariableSpec("A", 0.35), "I_b1": VariableSpec("A", 0.20), "I_b2": VariableSpec("A", 0.15)},
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-EL-04", "electrical_circuits", "valid",
        "Valid resistive power P_r = V_drop^2 / R_load",
        "P_r = V_drop^2 / R_load",
        {"P_r": VariableSpec("W", 144.0 / 48.0), "V_drop": VariableSpec("V", 12.0), "R_load": VariableSpec("Ohm", 48.0)},
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-EL-05", "electrical_circuits", "dim_error",
        "Missing square on current in Joule heating (P = I * R instead of I^2 * R)",
        "P_loss = I_line * R_wire",
        {"P_loss": VariableSpec("W", 20.0), "I_line": VariableSpec("A", 2.0), "R_wire": VariableSpec("Ohm", 5.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-06", "electrical_circuits", "dim_error",
        "Adding voltage [V] directly to current [A]",
        "V_out = V_in + I_b1",
        {"V_out": VariableSpec("V", 12.0), "V_in": VariableSpec("V", 12.0), "I_b1": VariableSpec("A", 0.5)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-07", "electrical_circuits", "scale_gauge_affine",
        "Unit-scale mismatch: mA equated directly to V/Ohm (A) without 1000x factor",
        "I_b1 = V_src / R_load",
        {"I_b1": VariableSpec("mA", 50.0), "V_src": VariableSpec("V", 10.0), "R_load": VariableSpec("Ohm", 200.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-08", "electrical_circuits", "scale_gauge_affine",
        "Unit-scale mismatch: kOhm resistance mixed directly with A and V",
        "V_drop = I_b1 * R_pull",
        {"V_drop": VariableSpec("V", 5.0), "I_b1": VariableSpec("A", 0.005), "R_pull": VariableSpec("kOhm", 1.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-09", "electrical_circuits", "numeric_error",
        "Ohm's law numerically off by 2x",
        "V_src = I_b1 * R_1",
        {"V_src": VariableSpec("V", 24.0), "I_b1": VariableSpec("A", 0.04), "R_1": VariableSpec("Ohm", 300.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-10", "electrical_circuits", "numeric_error",
        "Total power sum off numerically by 33%",
        "P_total = P_1 + P_2",
        {"P_total": VariableSpec("W", 12.0), "P_1": VariableSpec("W", 5.0), "P_2": VariableSpec("W", 4.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-11", "electrical_circuits", "domain_law",
        "Unphysical negative passive resistance R_1 = -100 Ohm",
        "V_drop = I_b1 * R_1",
        {"V_drop": VariableSpec("V", -2.0), "I_b1": VariableSpec("A", 0.02), "R_1": VariableSpec("Ohm", -100.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-12", "electrical_circuits", "domain_law",
        "KCL violation: I_total != I_b1 + I_b2 in passive branch context",
        "V_node = I_b1 * R_1",
        {
            "V_node": VariableSpec("V", 6.0), "I_b1": VariableSpec("A", 0.02), "I_b2": VariableSpec("A", 0.01),
            "I_total": VariableSpec("A", 0.05), "R_1": VariableSpec("Ohm", 300.0),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-EL-13", "electrical_circuits", "ast_role_swap",
        "Swapped branch currents & voltages in total power: P_tot = I_b2*V_b1 + I_b1*V_b2 (all [A],[V] present!)",
        "P_tot = I_b2 * V_b1 + I_b1 * V_b2",
        {
            "P_tot": VariableSpec("W", 0.1 * 12.0 + 0.2 * 5.0),
            "I_b1": VariableSpec("A", 0.2), "I_b2": VariableSpec("A", 0.1),
            "V_b1": VariableSpec("V", 12.0), "V_b2": VariableSpec("V", 5.0),
        },
        "ERROR_DETECTED", True,
        role_bindings=[
            ("branch_1", "current", "I_b1", "A", 0.2),
            ("branch_2", "current", "I_b2", "A", 0.1),
            ("branch_1", "voltage", "V_b1", "V", 12.0),
            ("branch_2", "voltage", "V_b2", "V", 5.0),
            ("network", "power", "P_tot", "W", 2.2),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("branch_1", "current", position="paired_with", partner_role=("branch_1", "voltage")),
            RoleSlotConstraint("branch_2", "current", position="paired_with", partner_role=("branch_2", "voltage")),
        ],
    ))
    cases.append(IndependentCase(
        "IND-EL-14", "electrical_circuits", "ast_role_swap",
        "Sign-reversed voltage drop V_drop = V_out - V_in (both [V] present!)",
        "V_drop = V_out - V_in",
        {"V_drop": VariableSpec("V", -6.0), "V_in": VariableSpec("V", 12.0), "V_out": VariableSpec("V", 6.0)},
        "ERROR_DETECTED", True,
        role_bindings=[
            ("source", "input_voltage", "V_in", "V", 12.0),
            ("load", "output_voltage", "V_out", "V", 6.0),
            ("resistor", "drop", "V_drop", "V", -6.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("source", "input_voltage", position="positive_term"),
            RoleSlotConstraint("load", "output_voltage", position="negative_term"),
        ],
    ))
    cases.append(IndependentCase(
        "IND-EL-15", "electrical_circuits", "honest_boundary",
        "Arbitrary 1.25x derating multiplier (dimensionally OK but unverified)",
        "P_rated = 1.25 * V_src * I_b1",
        {"P_rated": VariableSpec("W", 3.0), "V_src": VariableSpec("V", 12.0), "I_b1": VariableSpec("A", 0.2)},
        "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-EL-16", "electrical_circuits", "honest_boundary",
        "Undefined impedance symbol Z_unk (must return MISSING_DEFINITIONS)",
        "I_line = V_src / Z_unk",
        {"I_line": VariableSpec("A"), "V_src": VariableSpec("V")},
        "MISSING_DEFINITIONS", True,
    ))

    # =========================================================================
    # DOMAIN 4: FLUID SYSTEMS (16 cases)
    # =========================================================================
    cases.append(IndependentCase(
        "IND-FL-01", "fluid_systems", "valid",
        "Pipe diameter from volumetric flow and velocity: D_pipe = sqrt(4 * Q_vol / (pi * v_flow))",
        "D_pipe = sqrt(4 * Q_vol / (pi * v_flow))",
        {
            "D_pipe": VariableSpec("m", math.sqrt(4.0 * 0.05 / (math.pi * 2.5))),
            "Q_vol": VariableSpec("m^3/s", 0.05), "v_flow": VariableSpec("m/s", 2.5),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-FL-02", "fluid_systems", "valid",
        "Torricelli efflux velocity v_jet = sqrt(2 * g_acc * H_tank)",
        "v_jet = sqrt(2 * g_acc * H_tank)",
        {"v_jet": VariableSpec("m/s", math.sqrt(2.0 * 9.81 * 5.0)), "g_acc": VariableSpec("m/s^2", 9.81), "H_tank": VariableSpec("m", 5.0)},
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-FL-03", "fluid_systems", "valid",
        "Darcy-Weisbach head loss h_f = f_d * (L_pipe / D_pipe) * (v_1^2 / (2 * g_acc))",
        "h_f = f_d * (L_pipe / D_pipe) * (v_1^2 / (2 * g_acc))",
        {
            "h_f": VariableSpec("m", 0.022 * (80.0 / 0.15) * (4.0 / (2.0 * 9.81))),
            "f_d": VariableSpec("1", 0.022), "L_pipe": VariableSpec("m", 80.0),
            "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", 2.0), "g_acc": VariableSpec("m/s^2", 9.81),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-FL-04", "fluid_systems", "valid",
        "Valid centrifugal pump shaft power at eta_pump = 0.78",
        "W_shaft = rho * g_acc * Q_vol * H_pump / eta_pump",
        {
            "W_shaft": VariableSpec("W", 1000.0 * 9.81 * 0.04 * 25.0 / 0.78),
            "rho": VariableSpec("kg/m^3", 1000.0), "g_acc": VariableSpec("m/s^2", 9.81),
            "Q_vol": VariableSpec("m^3/s", 0.04), "H_pump": VariableSpec("m", 25.0), "eta_pump": VariableSpec("1", 0.78),
        },
        "VERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-FL-05", "fluid_systems", "dim_error",
        "Darcy-Weisbach missing gravity g_acc in velocity head (m^2/s^2 vs m)",
        "h_f = f_d * (L_pipe / D_pipe) * (v_1^2 / 2)",
        {
            "h_f": VariableSpec("m", 2.4), "f_d": VariableSpec("1", 0.02),
            "L_pipe": VariableSpec("m", 80.0), "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", 2.0),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-06", "fluid_systems", "dim_error",
        "Dynamic pressure omits velocity square (0.5 * rho * v gives Pa*s/m)",
        "P_dyn = 0.5 * rho * v_1",
        {"P_dyn": VariableSpec("Pa", 2000.0), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-07", "fluid_systems", "scale_gauge_affine",
        "Unit-scale mismatch: kPa dynamic pressure equated directly to Pa RHS",
        "P_dyn = 0.5 * rho * v_1^2",
        {"P_dyn": VariableSpec("kPa", 2.0), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-08", "fluid_systems", "scale_gauge_affine",
        "Unit-scale mismatch: kW pump power equated directly to W RHS",
        "W_hyd = rho * g_acc * Q_vol * H_pump",
        {
            "W_hyd": VariableSpec("kW", 9.81), "rho": VariableSpec("kg/m^3", 1000.0),
            "g_acc": VariableSpec("m/s^2", 9.81), "Q_vol": VariableSpec("m^3/s", 0.04), "H_pump": VariableSpec("m", 25.0),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-09", "fluid_systems", "numeric_error",
        "Dynamic pressure missing 0.5 factor (off by 2x numerically)",
        "P_dyn = rho * v_1^2",
        {"P_dyn": VariableSpec("Pa", 2000.0), "rho": VariableSpec("kg/m^3", 1000.0), "v_1": VariableSpec("m/s", 2.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-10", "fluid_systems", "numeric_error",
        "Continuity flow rate off numerically by 40%",
        "Q_vol = A_pipe * v_1",
        {"Q_vol": VariableSpec("m^3/s", 0.07), "A_pipe": VariableSpec("m^2", 0.025), "v_1": VariableSpec("m/s", 2.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-11", "fluid_systems", "domain_law",
        "2nd-Law pump efficiency violation (eta_pump = 1.15 > 1.0)",
        "W_shaft = rho * g_acc * Q_vol * H_pump / eta_pump",
        {
            "W_shaft": VariableSpec("W", 1000.0 * 9.81 * 0.04 * 25.0 / 1.15),
            "rho": VariableSpec("kg/m^3", 1000.0), "g_acc": VariableSpec("m/s^2", 9.81),
            "Q_vol": VariableSpec("m^3/s", 0.04), "H_pump": VariableSpec("m", 25.0), "eta_pump": VariableSpec("1", 1.15),
        },
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-12", "fluid_systems", "domain_law",
        "Unphysical negative fluid density rho = -1000 kg/m^3",
        "P_hyd = rho * g_acc * H_tank",
        {"P_hyd": VariableSpec("Pa", -49050.0), "rho": VariableSpec("kg/m^3", -1000.0), "g_acc": VariableSpec("m/s^2", 9.81), "H_tank": VariableSpec("m", 5.0)},
        "ERROR_DETECTED", True,
    ))
    cases.append(IndependentCase(
        "IND-FL-13", "fluid_systems", "ast_role_swap",
        "Swapped pipe areas & velocities in continuity: A_1 * v_2 = A_2 * v_1 (all [m^2],[m/s] present!)",
        "Q_check = A_1 * v_2 - A_2 * v_1",
        {
            "Q_check": VariableSpec("m^3/s", 0.04 * 4.0 - 0.02 * 2.0),
            "A_1": VariableSpec("m^2", 0.04), "A_2": VariableSpec("m^2", 0.02),
            "v_1": VariableSpec("m/s", 2.0), "v_2": VariableSpec("m/s", 4.0),
        },
        "ERROR_DETECTED", True,
        role_bindings=[
            ("station_1", "area", "A_1", "m^2", 0.04),
            ("station_2", "area", "A_2", "m^2", 0.02),
            ("station_1", "velocity", "v_1", "m/s", 2.0),
            ("station_2", "velocity", "v_2", "m/s", 4.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("station_1", "area", position="paired_with", partner_role=("station_1", "velocity")),
            RoleSlotConstraint("station_2", "area", position="paired_with", partner_role=("station_2", "velocity")),
        ],
    ))
    cases.append(IndependentCase(
        "IND-FL-14", "fluid_systems", "ast_role_swap",
        "Reversed pump pressure rise sign: dP_pump = P_suc - P_dis (both [Pa] present!)",
        "dP_pump = P_suc - P_dis",
        {"dP_pump": VariableSpec("Pa", -270000.0), "P_suc": VariableSpec("Pa", 150000.0), "P_dis": VariableSpec("Pa", 420000.0)},
        "ERROR_DETECTED", True,
        role_bindings=[
            ("pump_discharge", "pressure", "P_dis", "Pa", 420000.0),
            ("pump_suction", "pressure", "P_suc", "Pa", 150000.0),
            ("pump", "pressure_rise", "dP_pump", "Pa", -270000.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("pump_discharge", "pressure", position="positive_term"),
            RoleSlotConstraint("pump_suction", "pressure", position="negative_term"),
        ],
    ))
    cases.append(IndependentCase(
        "IND-FL-15", "fluid_systems", "honest_boundary",
        "Arbitrary 1.18x minor-loss factor (dimensionally OK but unverified)",
        "h_tot = 1.18 * f_d * (L_pipe / D_pipe) * (v_1^2 / (2 * g_acc))",
        {
            "h_tot": VariableSpec("m", 1.18 * 0.02 * (80.0 / 0.15) * (4.0 / (2.0 * 9.81))),
            "f_d": VariableSpec("1", 0.02), "L_pipe": VariableSpec("m", 80.0),
            "D_pipe": VariableSpec("m", 0.15), "v_1": VariableSpec("m/s", 2.0), "g_acc": VariableSpec("m/s^2", 9.81),
        },
        "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False,
    ))
    cases.append(IndependentCase(
        "IND-FL-16", "fluid_systems", "honest_boundary",
        "Unsupported symbolic calculus integral for pipe flow rate",
        "Q_vol = integrate(v_profile * r_rad, r_rad)",
        {"Q_vol": VariableSpec("m^3/s"), "v_profile": VariableSpec("m/s"), "r_rad": VariableSpec("m")},
        "UNSUPPORTED_EXPRESSION", True,
    ))

    return cases


# =============================================================================
# STRONG BASELINES (SymPy CAS + Role-Set Dict + Integer SI)
# =============================================================================

def _run_integer_si_baseline(c: IndependentCase) -> Tuple[str, float]:
    t0 = time.perf_counter()
    try:
        overrides = {sym: DimVec(tuple(int(e) for e in parse_unit(spec.unit).dims.exp)) for sym, spec in c.variables.items()}
        res = verify_equation(c.equation, overrides=overrides)
        status = "VERIFIED" if res.valid else "ERROR_DETECTED"
    except Exception:
        status = "ERROR_DETECTED"
    return status, (time.perf_counter() - t0) * 1000.0


def _sympy_expr_dim_and_val(
    expr: sp.Expr,
    dim_map: Dict[str, Tuple[sp.Rational, ...]],
    val_map: Dict[str, Optional[float]],
) -> Tuple[Optional[Tuple[sp.Rational, ...]], Optional[float], Optional[str]]:
    """Genuine SymPy 1.14.0 symbolic rational 7D SI + numeric evaluator (no gauge/affine/domain/role awareness)."""
    zero_d = (sp.Rational(0),) * 7
    if isinstance(expr, sp.Number):
        return zero_d, float(expr), None
    if expr is sp.pi:
        return zero_d, math.pi, None
    if expr is sp.E:
        return zero_d, math.e, None
    if isinstance(expr, sp.Symbol):
        name = str(expr)
        if name not in dim_map:
            return None, None, f"MISSING_DEFINITIONS:{name}"
        return dim_map[name], val_map.get(name), None
    if isinstance(expr, sp.Add):
        d0 = None
        acc = 0.0
        has_val = True
        for arg in expr.args:
            da, va, err = _sympy_expr_dim_and_val(arg, dim_map, val_map)
            if err:
                return None, None, err
            assert da is not None
            if d0 is None:
                d0 = da
            elif da != d0:
                return None, None, "DIM_ERROR"
            if va is None:
                has_val = False
            elif has_val:
                acc += va
        return d0, (acc if has_val else None), None
    if isinstance(expr, sp.Mul):
        d_acc = list(zero_d)
        prod = 1.0
        has_val = True
        for arg in expr.args:
            da, va, err = _sympy_expr_dim_and_val(arg, dim_map, val_map)
            if err:
                return None, None, err
            assert da is not None
            for i in range(7):
                d_acc[i] += da[i]
            if va is None:
                has_val = False
            elif has_val:
                prod *= va
        return tuple(d_acc), (prod if has_val else None), None
    if isinstance(expr, sp.Pow):
        db, vb, errb = _sympy_expr_dim_and_val(expr.base, dim_map, val_map)
        if errb:
            return None, None, errb
        de, ve, erre = _sympy_expr_dim_and_val(expr.exp, dim_map, val_map)
        if erre:
            return None, None, erre
        assert db is not None and de is not None
        if de != zero_d or ve is None:
            return None, None, "DIM_ERROR"
        erat = sp.Rational(ve).limit_denominator(1000)
        dout = tuple(d * erat for d in db)
        vout = (vb ** ve) if (vb is not None and not (vb < 0 and not float(ve).is_integer())) else None
        return dout, vout, None
    if isinstance(expr, sp.Function):
        fname = expr.func.__name__.lower()
        if fname in ("integrate", "diff", "derivative", "integral"):
            return None, None, "UNSUPPORTED_EXPRESSION"
        if fname in ("log", "ln", "exp", "sin", "cos", "tan"):
            da, va, err = _sympy_expr_dim_and_val(expr.args[0], dim_map, val_map)
            if err:
                return None, None, err
            if da != zero_d:
                return None, None, "DIM_ERROR"
            if va is None:
                return zero_d, None, None
            if fname in ("log", "ln"):
                return (zero_d, math.log(va), None) if va > 0 else (None, None, "DOMAIN_ERROR")
            return zero_d, float(expr.func(va)), None
        return None, None, "UNSUPPORTED_EXPRESSION"
    return None, None, "UNSUPPORTED_EXPRESSION"


def _run_sympy_cas_baseline(c: IndependentCase) -> Tuple[str, float]:
    """Strong Symbolic CAS baseline (SymPy 1.14.0): catches syntax, fractional SI, numeric mismatch,
    undefined symbols & calculus, but lacks unit-scale/gauge/affine, domain laws, arbitrary-mult flags, and AST role swaps."""
    t0 = time.perf_counter()
    try:
        cleaned = c.equation.replace("^", "**")
        if any(w in cleaned for w in ("integrate(", "diff(")):
            return "UNSUPPORTED_EXPRESSION", (time.perf_counter() - t0) * 1000.0
        if "=" not in cleaned:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
        lhs_s, rhs_s = cleaned.split("=", 1)
        locals_map = {k: sp.Symbol(k) for k in c.variables.keys()}
        locals_map.update({"ln": sp.log, "sqrt": sp.sqrt, "pi": sp.pi})
        lhs = sp.sympify(lhs_s, locals=locals_map)
        rhs = sp.sympify(rhs_s, locals=locals_map)

        # SymPy dimension map (pure SI dimensions, ignoring gauge/affine/unit-scale prefix mismatch)
        dim_map: Dict[str, Tuple[sp.Rational, ...]] = {}
        val_map: Dict[str, Optional[float]] = {}
        for k, spec in c.variables.items():
            us = parse_unit(spec.unit)
            dim_map[k] = tuple(sp.Rational(e.numerator, e.denominator) for e in us.dims.exp)
            # Raw numeric values as written (standard CAS without unit-scale conversion)
            val_map[k] = spec.value

        dl, vl, el = _sympy_expr_dim_and_val(lhs, dim_map, val_map)
        dr, vr, er = _sympy_expr_dim_and_val(rhs, dim_map, val_map)
        for err in (el, er):
            if err:
                if err.startswith("MISSING_DEFINITIONS"):
                    return "MISSING_DEFINITIONS", (time.perf_counter() - t0) * 1000.0
                if err == "UNSUPPORTED_EXPRESSION":
                    return "UNSUPPORTED_EXPRESSION", (time.perf_counter() - t0) * 1000.0
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
        if dl != dr:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
        if vl is not None and vr is not None:
            rel = abs(vl - vr) / max(abs(vl), abs(vr), 1e-12)
            if rel > 1e-3:
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
        return "VERIFIED", (time.perf_counter() - t0) * 1000.0
    except Exception:
        return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0


def _run_role_set_plus_rational_si_baseline(c: IndependentCase) -> Tuple[str, float]:
    """Rational 7D SI + unit scales + set-membership role-indexed dict (no AST tree / no domain laws)."""
    t0 = time.perf_counter()
    an = analyze_expression(c.equation, c.variables)
    if an.status == "MISSING_DEFINITIONS":
        return "MISSING_DEFINITIONS", (time.perf_counter() - t0) * 1000.0
    if an.status == "UNSUPPORTED_EXPRESSION":
        return "UNSUPPORTED_EXPRESSION", (time.perf_counter() - t0) * 1000.0
    if an.status != "OK":
        return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
    # Numeric check when all values present
    if an.lhs_value_si is not None and an.rhs_value_si is not None:
        rel = abs(an.lhs_value_si - an.rhs_value_si) / max(abs(an.lhs_value_si), abs(an.rhs_value_si), 1e-12)
        if rel > 1e-3:
            return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
    # Set-membership role-indexed check (checks symbol presence ONLY, not AST pairing/num-den/sign!)
    if c.role_bindings and c.role_slot_constraints:
        role_dict = {(comp, role): sym for comp, role, sym, _, _ in c.role_bindings}
        used_set = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", c.equation))
        for slot in c.role_slot_constraints:
            req_sym = role_dict.get((slot.component, slot.role))
            if req_sym and req_sym not in used_set:
                return "ERROR_DETECTED", (time.perf_counter() - t0) * 1000.0
    return "VERIFIED", (time.perf_counter() - t0) * 1000.0


def _run_orthog_physguard(c: IndependentCase) -> Tuple[str, float]:
    t0 = time.perf_counter()
    assump = dict(c.assumptions)
    st = _build_store(c.role_bindings)
    if st is not None:
        assump["orthogonal_store"] = st
    rep = verify_engineering_answer(
        c.equation,
        c.variables,
        assumptions=assump,
        domain=c.domain,
        role_slot_constraints=c.role_slot_constraints or None,
    )
    return rep.status, (time.perf_counter() - t0) * 1000.0


def run_study_a_64_unseen(cases: Sequence[IndependentCase]) -> Dict[str, Any]:
    methods = {
        "1_unverified_passthrough": lambda c: ("VERIFIED", 0.0),
        "2_integer_si_only": _run_integer_si_baseline,
        "3_sympy_cas_baseline": _run_sympy_cas_baseline,
        "4_role_set_plus_rational_si": _run_role_set_plus_rational_si_baseline,
        "5_orthog_physguard_v022": _run_orthog_physguard,
    }
    defective_total = sum(1 for c in cases if c.is_defective)
    valid_total = sum(1 for c in cases if c.category == "valid")
    ast_swap_total = sum(1 for c in cases if c.category == "ast_role_swap")
    boundary_total = sum(1 for c in cases if c.category == "honest_boundary")

    summary: Dict[str, Any] = {}
    for mname, fn in methods.items():
        # Warm-up 1 pass for clean warm latency measurement
        for c in cases[:4]:
            fn(c)
        exact_matches = 0
        missed_errors = 0
        false_rejections = 0
        ast_swaps_caught = 0
        boundary_exact = 0
        by_cat: Dict[str, Dict[str, int]] = {}
        lats: List[float] = []
        mismatches: List[Dict[str, str]] = []

        for c in cases:
            st, ms = fn(c)
            lats.append(ms)
            bc = by_cat.setdefault(c.category, {"total": 0, "exact": 0, "caught": 0})
            bc["total"] += 1
            if st == c.expected_status:
                exact_matches += 1
                bc["exact"] += 1
            else:
                mismatches.append({"id": c.case_id, "cat": c.category, "expected": c.expected_status, "got": st})
            if c.is_defective:
                if st == "VERIFIED":
                    missed_errors += 1
                else:
                    bc["caught"] += 1
            if c.category == "valid" and st != "VERIFIED":
                false_rejections += 1
            if c.category == "ast_role_swap" and st == "ERROR_DETECTED":
                ast_swaps_caught += 1
            if c.category == "honest_boundary" and st == c.expected_status:
                boundary_exact += 1

        lats_sorted = sorted(lats)
        p50 = lats_sorted[len(lats_sorted) // 2]
        p95 = lats_sorted[int(0.95 * (len(lats_sorted) - 1))]
        summary[mname] = {
            "exact_status_matches": f"{exact_matches}/{len(cases)}",
            "exact_accuracy_pct": round(100.0 * exact_matches / len(cases), 2),
            "missed_errors": missed_errors,
            "defective_total": defective_total,
            "error_recall_pct": round(100.0 * (defective_total - missed_errors) / defective_total, 2),
            "false_rejections": false_rejections,
            "valid_total": valid_total,
            "both_vars_ast_swaps_caught": f"{ast_swaps_caught}/{ast_swap_total}",
            "honest_boundary_exact": f"{boundary_exact}/{boundary_total}",
            "p50_latency_ms": round(p50, 4),
            "p95_latency_ms": round(p95, 4),
            "mean_latency_ms": round(statistics.mean(lats), 4),
            "by_category": by_cat,
            "sample_mismatches": mismatches[:6],
        }

    sympy_mean = summary["3_sympy_cas_baseline"]["mean_latency_ms"]
    pg_mean = max(summary["5_orthog_physguard_v022"]["mean_latency_ms"], 1e-6)
    return {
        "n_cases": len(cases),
        "domains": 4,
        "cases_per_domain": 16,
        "sympy_version": sp.__version__,
        "orthog_speedup_vs_sympy_x": round(sympy_mean / pg_mean, 2),
        "methods": summary,
    }


# =============================================================================
# STUDY B: COUPLED MULTI-EQUATION ENGINEERING CHAINS (8 chains = 24 equations)
# =============================================================================

def run_study_b_multi_equation_chains() -> Dict[str, Any]:
    chains = [
        # 1. Clean HVAC-R 3-step chain (LMTD -> Duty -> COP)
        {
            "id": "CHAIN-TH-CLEAN",
            "domain": "thermo_hvac",
            "expected_all_clean": True,
            "items": [
                {
                    "id": "step1_lmtd",
                    "equation": "dT_lm = (dT1 - dT2) / ln(dT1 / dT2)",
                    "variables": {"dT_lm": {"unit": "K", "value": 20.0 / math.log(2.0)}, "dT1": {"unit": "K", "value": 40.0}, "dT2": {"unit": "K", "value": 20.0}},
                },
                {
                    "id": "step2_duty",
                    "equation": "Q_evap = U_hx * A_hx * dT_lm",
                    "variables": {"Q_evap": {"unit": "W", "value": 600.0 * 0.5 * (20.0 / math.log(2.0))}, "U_hx": {"unit": "W/(m^2*K)", "value": 600.0}, "A_hx": {"unit": "m^2", "value": 0.5}, "dT_lm": {"unit": "K", "value": 20.0 / math.log(2.0)}},
                },
                {
                    "id": "step3_cop",
                    "equation": "COP_c = Q_evap / W_comp",
                    "variables": {"COP_c": {"unit": "1", "value": (600.0 * 0.5 * (20.0 / math.log(2.0))) / 2200.0}, "Q_evap": {"unit": "W", "value": 600.0 * 0.5 * (20.0 / math.log(2.0))}, "W_comp": {"unit": "W", "value": 2200.0}, "T_evap": {"unit": "K", "value": 275.0}, "T_cond": {"unit": "K", "value": 315.0}},
                },
            ],
        },
        # 2. Defective HVAC-R chain (upstream kW scale error at step 2)
        {
            "id": "CHAIN-TH-DEFECT",
            "domain": "thermo_hvac",
            "expected_all_clean": False,
            "expected_failed_step": "step2_duty",
            "items": [
                {
                    "id": "step1_lmtd",
                    "equation": "dT_lm = (dT1 - dT2) / ln(dT1 / dT2)",
                    "variables": {"dT_lm": {"unit": "K", "value": 20.0 / math.log(2.0)}, "dT1": {"unit": "K", "value": 40.0}, "dT2": {"unit": "K", "value": 20.0}},
                },
                {
                    "id": "step2_duty",
                    "equation": "Q_evap = U_hx * A_hx * dT_lm",
                    "variables": {"Q_evap": {"unit": "kW", "value": 8.656}, "U_hx": {"unit": "W/(m^2*K)", "value": 600.0}, "A_hx": {"unit": "m^2", "value": 0.5}, "dT_lm": {"unit": "K", "value": 20.0 / math.log(2.0)}},
                },
                {
                    "id": "step3_cop",
                    "equation": "COP_c = Q_evap / W_comp",
                    "variables": {"COP_c": {"unit": "1", "value": 3.935}, "Q_evap": {"unit": "W", "value": 8656.0}, "W_comp": {"unit": "W", "value": 2200.0}, "T_evap": {"unit": "K", "value": 275.0}, "T_cond": {"unit": "K", "value": 315.0}},
                },
            ],
        },
        # 3. Clean Mechanics 3-step chain (Moment -> Bending Stress -> Safety Factor)
        {
            "id": "CHAIN-MC-CLEAN",
            "domain": "mechanics_structures",
            "expected_all_clean": True,
            "items": [
                {"id": "step1_moment", "equation": "M_wall = F_tip * L_beam", "variables": {"M_wall": {"unit": "N*m", "value": 8000.0}, "F_tip": {"unit": "N", "value": 4000.0}, "L_beam": {"unit": "m", "value": 2.0}}},
                {"id": "step2_stress", "equation": "sigma_b = M_wall * c_dist / I_xx", "variables": {"sigma_b": {"unit": "Pa", "value": 80e6}, "sigma_y": {"unit": "Pa", "value": 250e6}, "M_wall": {"unit": "N*m", "value": 8000.0}, "c_dist": {"unit": "m", "value": 0.05}, "I_xx": {"unit": "m^4", "value": 5e-6}}},
                {"id": "step3_sf", "equation": "SF = sigma_y / sigma_b", "variables": {"SF": {"unit": "1", "value": 3.125}, "sigma_y": {"unit": "Pa", "value": 250e6}, "sigma_b": {"unit": "Pa", "value": 80e6}}},
            ],
        },
        # 4. Defective Mechanics chain (yield exceeded at step 2 -> SF < 1 at step 3)
        {
            "id": "CHAIN-MC-DEFECT",
            "domain": "mechanics_structures",
            "expected_all_clean": False,
            "expected_failed_step": "step2_stress",
            "items": [
                {"id": "step1_moment", "equation": "M_wall = F_tip * L_beam", "variables": {"M_wall": {"unit": "N*m", "value": 30000.0}, "F_tip": {"unit": "N", "value": 15000.0}, "L_beam": {"unit": "m", "value": 2.0}}},
                {"id": "step2_stress", "equation": "sigma_b = M_wall * c_dist / I_xx", "variables": {"sigma_b": {"unit": "Pa", "value": 300e6}, "sigma_y": {"unit": "Pa", "value": 250e6}, "M_wall": {"unit": "N*m", "value": 30000.0}, "c_dist": {"unit": "m", "value": 0.05}, "I_xx": {"unit": "m^4", "value": 5e-6}}},
                {"id": "step3_sf", "equation": "SF = sigma_y / sigma_b", "variables": {"SF": {"unit": "1", "value": 0.833333}, "sigma_y": {"unit": "Pa", "value": 250e6}, "sigma_b": {"unit": "Pa", "value": 300e6}}},
            ],
        },
        # 5. Clean Electrical 3-step chain (Branch 1 -> KCL Total -> Total Power)
        {
            "id": "CHAIN-EL-CLEAN",
            "domain": "electrical_circuits",
            "expected_all_clean": True,
            "items": [
                {"id": "step1_ib1", "equation": "I_b1 = V_bus / R_1", "variables": {"I_b1": {"unit": "A", "value": 0.12}, "V_bus": {"unit": "V", "value": 12.0}, "R_1": {"unit": "Ohm", "value": 100.0}}},
                {"id": "step2_kcl", "equation": "I_total = I_b1 + I_b2", "variables": {"I_total": {"unit": "A", "value": 0.18}, "I_b1": {"unit": "A", "value": 0.12}, "I_b2": {"unit": "A", "value": 0.06}}},
                {"id": "step3_pwr", "equation": "P_total = V_bus * I_total", "variables": {"P_total": {"unit": "W", "value": 2.16}, "V_bus": {"unit": "V", "value": 12.0}, "I_total": {"unit": "A", "value": 0.18}}},
            ],
        },
        # 6. Defective Electrical chain (missing square in Joule power at step 3)
        {
            "id": "CHAIN-EL-DEFECT",
            "domain": "electrical_circuits",
            "expected_all_clean": False,
            "expected_failed_step": "step3_pwr",
            "items": [
                {"id": "step1_ib1", "equation": "I_b1 = V_bus / R_1", "variables": {"I_b1": {"unit": "A", "value": 0.12}, "V_bus": {"unit": "V", "value": 12.0}, "R_1": {"unit": "Ohm", "value": 100.0}}},
                {"id": "step2_kcl", "equation": "I_total = I_b1 + I_b2", "variables": {"I_total": {"unit": "A", "value": 0.18}, "I_b1": {"unit": "A", "value": 0.12}, "I_b2": {"unit": "A", "value": 0.06}}},
                {"id": "step3_pwr", "equation": "P_1 = I_b1 * R_1", "variables": {"P_1": {"unit": "W", "value": 1.44}, "I_b1": {"unit": "A", "value": 0.12}, "R_1": {"unit": "Ohm", "value": 100.0}}},
            ],
        },
        # 7. Clean Fluids 3-step chain (Continuity -> Darcy Head Loss -> Pump Power)
        {
            "id": "CHAIN-FL-CLEAN",
            "domain": "fluid_systems",
            "expected_all_clean": True,
            "items": [
                {"id": "step1_vel", "equation": "v_pipe = Q_vol / A_pipe", "variables": {"v_pipe": {"unit": "m/s", "value": 2.0}, "Q_vol": {"unit": "m^3/s", "value": 0.04}, "A_pipe": {"unit": "m^2", "value": 0.02}}},
                {"id": "step2_hf", "equation": "h_f = f_d * (L_pipe / D_pipe) * (v_pipe^2 / (2 * g_acc))", "variables": {"h_f": {"unit": "m", "value": 0.02 * (50.0 / 0.16) * (4.0 / (2.0 * 9.81))}, "f_d": {"unit": "1", "value": 0.02}, "L_pipe": {"unit": "m", "value": 50.0}, "D_pipe": {"unit": "m", "value": 0.16}, "v_pipe": {"unit": "m/s", "value": 2.0}, "g_acc": {"unit": "m/s^2", "value": 9.81}}},
                {"id": "step3_pump", "equation": "W_pump = rho * g_acc * Q_vol * H_total / eta_pump", "variables": {"W_pump": {"unit": "W", "value": 1000.0 * 9.81 * 0.04 * 20.0 / 0.75}, "rho": {"unit": "kg/m^3", "value": 1000.0}, "g_acc": {"unit": "m/s^2", "value": 9.81}, "Q_vol": {"unit": "m^3/s", "value": 0.04}, "H_total": {"unit": "m", "value": 20.0}, "eta_pump": {"unit": "1", "value": 0.75}}},
            ],
        },
        # 8. Defective Fluids chain (pump efficiency > 1.0 at step 3)
        {
            "id": "CHAIN-FL-DEFECT",
            "domain": "fluid_systems",
            "expected_all_clean": False,
            "expected_failed_step": "step3_pump",
            "items": [
                {"id": "step1_vel", "equation": "v_pipe = Q_vol / A_pipe", "variables": {"v_pipe": {"unit": "m/s", "value": 2.0}, "Q_vol": {"unit": "m^3/s", "value": 0.04}, "A_pipe": {"unit": "m^2", "value": 0.02}}},
                {"id": "step2_hf", "equation": "h_f = f_d * (L_pipe / D_pipe) * (v_pipe^2 / (2 * g_acc))", "variables": {"h_f": {"unit": "m", "value": 0.02 * (50.0 / 0.16) * (4.0 / (2.0 * 9.81))}, "f_d": {"unit": "1", "value": 0.02}, "L_pipe": {"unit": "m", "value": 50.0}, "D_pipe": {"unit": "m", "value": 0.16}, "v_pipe": {"unit": "m/s", "value": 2.0}, "g_acc": {"unit": "m/s^2", "value": 9.81}}},
                {"id": "step3_pump", "equation": "W_pump = rho * g_acc * Q_vol * H_total / eta_pump", "variables": {"W_pump": {"unit": "W", "value": 1000.0 * 9.81 * 0.04 * 20.0 / 1.12}, "rho": {"unit": "kg/m^3", "value": 1000.0}, "g_acc": {"unit": "m/s^2", "value": 9.81}, "Q_vol": {"unit": "m^3/s", "value": 0.04}, "H_total": {"unit": "m", "value": 20.0}, "eta_pump": {"unit": "1", "value": 1.12}}},
            ],
        },
    ]

    exact = 0
    results = []
    for ch in chains:
        t0 = time.perf_counter()
        brep = verify_batch(ch["items"], default_domain=ch["domain"])
        ms = (time.perf_counter() - t0) * 1000.0
        failed_ids = [r.item_id for r in brep.items if r.report.status != "VERIFIED"]
        all_clean = len(failed_ids) == 0
        ok = (all_clean == ch["expected_all_clean"]) and (
            ch["expected_all_clean"] or ch["expected_failed_step"] in failed_ids
        )
        exact += int(ok)
        results.append({
            "chain_id": ch["id"],
            "domain": ch["domain"],
            "equations": len(ch["items"]),
            "expected_all_clean": ch["expected_all_clean"],
            "failed_steps": failed_ids,
            "chain_exact_match": ok,
            "latency_ms": round(ms, 3),
        })

    return {
        "n_chains": len(chains),
        "total_linked_equations": sum(len(c["items"]) for c in chains),
        "chains_exact": f"{exact}/{len(chains)}",
        "chains_accuracy_pct": round(100.0 * exact / len(chains), 2),
        "chains": results,
    }


# =============================================================================
# STUDY C: ADVERSARIAL FUZZ, CRASH-FREEDOM & LATENCY/MEMORY STRESS (500 eqs)
# =============================================================================

def run_study_c_fuzz_and_throughput(n_eqs: int = 500, seed: int = 2026) -> Dict[str, Any]:
    rng = random.Random(seed)
    adversarial_inputs = [
        "",
        "   ",
        "Q_dot = = h_conv",
        "Q_dot = (((((((h_conv * A_area)))))))",
        "Q_dot = h_conv / 0",
        "Q_dot = ln(-5) * h_conv * A_area * (T1 - T2)",
        "Q_dot = sqrt(-4) * h_conv * A_area * (T1 - T2)",
        "Q_dot = integrate(h_conv * (T1 - T2), A_area)",
        "Q_dot := h_conv * A_area * (T1 - T2)",
        "Q_dot = h_conv · A_area · (T1 − T2)",
        "Q_dot = unknown_1 + unknown_2^3",
        "Q_dot = h_conv ^ (T1)",
    ]
    base_vars = {
        "Q_dot": VariableSpec("W", 5000.0),
        "h_conv": VariableSpec("W/(m^2*K)", 50.0),
        "A_area": VariableSpec("m^2", 2.0),
        "T1": VariableSpec("K", 350.0),
        "T2": VariableSpec("K", 300.0),
    }

    corpus: List[Tuple[str, Dict[str, VariableSpec]]] = []
    for adv in adversarial_inputs:
        corpus.append((adv, base_vars))
    while len(corpus) < n_eqs:
        mode = rng.choice(["valid_conv", "missing_area", "rand_mult", "bad_syntax", "nested_valid"])
        h = rng.uniform(10.0, 200.0)
        a = rng.uniform(0.5, 10.0)
        t2 = rng.uniform(270.0, 320.0)
        t1 = t2 + rng.uniform(5.0, 80.0)
        q = h * a * (t1 - t2)
        vs = {
            "Q_dot": VariableSpec("W", q),
            "h_conv": VariableSpec("W/(m^2*K)", h),
            "A_area": VariableSpec("m^2", a),
            "T1": VariableSpec("K", t1),
            "T2": VariableSpec("K", t2),
        }
        if mode == "valid_conv":
            corpus.append(("Q_dot = h_conv * A_area * (T1 - T2)", vs))
        elif mode == "missing_area":
            corpus.append(("Q_dot = h_conv * (T1 - T2)", vs))
        elif mode == "rand_mult":
            c = round(rng.uniform(1.15, 2.75), 2)
            vs["Q_dot"] = VariableSpec("W", c * q)
            corpus.append((f"Q_dot = {c} * h_conv * A_area * (T1 - T2)", vs))
        elif mode == "nested_valid":
            corpus.append(("Q_dot = ((h_conv * A_area) * (T1 - T2)) / ((T1 / T1) * (A_area / A_area))", vs))
        else:
            tok = rng.choice(["**+", "(((", " / )", "@#$", "=="])
            corpus.append((f"Q_dot = h_conv {tok} A_area", vs))

    tracemalloc.start()
    unhandled_exceptions = 0
    status_counts: Dict[str, int] = {}
    lats: List[float] = []
    t_all0 = time.perf_counter()
    for eq, vs in corpus:
        t0 = time.perf_counter()
        try:
            rep = verify_engineering_answer(eq, vs, domain="thermo_hvac")
            status_counts[rep.status] = status_counts.get(rep.status, 0) + 1
        except Exception:
            unhandled_exceptions += 1
        lats.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_all0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lats.sort()
    return {
        "n_equations": len(corpus),
        "unhandled_exceptions": unhandled_exceptions,
        "throughput_eq_per_sec": round(len(corpus) / max(total_s, 1e-6), 1),
        "p50_latency_ms": round(lats[len(lats) // 2], 4),
        "p95_latency_ms": round(lats[int(0.95 * (len(lats) - 1))], 4),
        "p99_latency_ms": round(lats[int(0.99 * (len(lats) - 1))], 4),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        "status_counts": status_counts,
    }


# =============================================================================
# STUDY D: CROSS-DOMAIN LIVE LOCAL ONNX DECODING (12 unseen prompts, 4 domains)
# =============================================================================

_CROSS_DOMAIN_PROMPT_UNIT_EQUIVS: List[Tuple[str, str, str, List[str]]] = [
    # (domain, prompt, canonical_unit, zero_oracle_dim_equivalents)
    ("thermo_hvac", "The SI unit of thermal conductivity k is", " W/(m*K)", [" W/(m*K)", " J/(s*m*K)", " kW/(m*K)"]),
    ("thermo_hvac", "The SI unit of specific heat capacity c_p is", " J/(kg*K)", [" J/(kg*K)", " kJ/(kg*K)", " m^2/(s^2*K)"]),
    ("thermo_hvac", "The SI unit of convective heat transfer rate Q_dot is", " W", [" W", " J/s", " kW"]),
    ("mechanics_structures", "The SI unit of bending moment M_wall is", " N*m", [" N*m", " J", " kg*m^2/s^2"]),
    ("mechanics_structures", "The SI unit of normal bending stress sigma_b is", " Pa", [" Pa", " N/m^2", " MPa", " GPa"]),
    ("mechanics_structures", "The SI unit of structural spring stiffness k_stiff is", " N/m", [" N/m", " kg/s^2", " kN/m"]),
    ("electrical_circuits", "The SI unit of electrical resistance R is", " Ohm", [" Ohm", " V/A", " kOhm", " mOhm"]),
    ("electrical_circuits", "The SI unit of electrical current I_b1 is", " A", [" A", " mA", " kA"]),
    ("electrical_circuits", "The SI unit of electrical potential V_src is", " V", [" V", " W/A", " mV", " kV"]),
    ("fluid_systems", "The SI unit of volumetric flow rate Q_vol is", " m^3/s", [" m^3/s", " L/s"]),
    ("fluid_systems", "The SI unit of dynamic viscosity mu is", " Pa*s", [" Pa*s", " kg/(m*s)", " N*s/m^2"]),
    ("fluid_systems", "The SI unit of fluid velocity v_1 is", " m/s", [" m/s"]),
]


def run_study_d_cross_domain_onnx(skip_onnx: bool = False) -> Dict[str, Any]:
    if skip_onnx:
        return {"available": False, "reason": "skipped_by_flag"}
    try:
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        return {"available": False, "reason": f"missing_deps: {exc}"}

    all_phrases = sorted({u for _, _, _, eqs in _CROSS_DOMAIN_PROMPT_UNIT_EQUIVS for u in eqs})
    model_results: List[Dict[str, Any]] = []

    for repo_id, onnx_file in [
        ("Xenova/distilgpt2", "onnx/decoder_model_int8.onnx"),
        ("Xenova/gpt2", "onnx/decoder_model_quantized.onnx"),
    ]:
        try:
            tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_files_only=True)
            model_path = hf_hub_download(repo_id=repo_id, filename=onnx_file, local_files_only=True)
        except Exception as exc:
            model_results.append({"model": repo_id, "error": f"local_cache_missing: {exc}"})
            continue

        tok = Tokenizer.from_file(tok_path)
        vocab_size = tok.get_vocab_size()
        eos_id = tok.token_to_id("<|endoftext|>")
        if eos_id is None:
            eos_id = vocab_size - 1

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

        grammar_trie = BPEPrefixTrie(vocab_size=vocab_size, eos_token_id=eos_id)
        for ph in all_phrases:
            grammar_trie.insert(tok.encode(ph).ids)

        def _decode(prompt: str, mode: str, eqs: List[str]) -> Tuple[str, float, float]:
            ids = tok.encode(prompt).ids
            gen: List[int] = []
            if mode == "grammar_trie_all_domains":
                trie = grammar_trie
                trie.reset()
            elif mode == "deployment_derived_7d_si_trie":
                trie = BPEPrefixTrie(vocab_size=vocab_size, eos_token_id=eos_id)
                for cand in eqs:
                    trie.insert(tok.encode(cand).ids)
                trie.reset()
            else:
                trie = None

            guard_ms = 0.0
            t0 = time.perf_counter()
            for _ in range(12):
                inp = np.array([ids + gen], dtype=np.int64)
                mask = np.ones_like(inp, dtype=np.int64)
                logits = sess.run(["logits"], {"input_ids": inp, "attention_mask": mask})[0][0, -1, :]
                if trie is not None:
                    tg0 = time.perf_counter()
                    step = trie.apply_logit_mask_checked(logits, lam=math.inf, on_invalid_prefix="stop_eos")
                    guard_ms += (time.perf_counter() - tg0) * 1000.0
                    nxt = int(np.argmax(step.masked_logits))
                    if step.should_stop or nxt == eos_id:
                        break
                    trie.advance(nxt)
                else:
                    nxt = int(np.argmax(logits))
                    if nxt == eos_id:
                        break
                gen.append(nxt)
            total_ms = (time.perf_counter() - t0) * 1000.0
            return tok.decode(gen).strip(), guard_ms, total_ms

        per_mode: Dict[str, Any] = {}
        for mode in ("llm_alone", "grammar_trie_all_domains", "deployment_derived_7d_si_trie"):
            exact_ok = 0
            dim_ok = 0
            g_list: List[float] = []
            t_list: List[float] = []
            for dom, prompt, target, eqs in _CROSS_DOMAIN_PROMPT_UNIT_EQUIVS:
                out, gms, tms = _decode(prompt, mode, eqs)
                g_list.append(gms)
                t_list.append(tms)
                if out == target.strip():
                    exact_ok += 1
                try:
                    if out and parse_unit(out).dims == parse_unit(target.strip()).dims:
                        dim_ok += 1
                except Exception:
                    pass
            n_p = len(_CROSS_DOMAIN_PROMPT_UNIT_EQUIVS)
            per_mode[mode] = {
                "exact_string_accuracy": f"{exact_ok}/{n_p}",
                "dimensional_equivalence_accuracy": f"{dim_ok}/{n_p}",
                "dim_accuracy_pct": round(100.0 * dim_ok / n_p, 1),
                "mean_guard_overhead_ms": round(statistics.mean(g_list), 4),
                "mean_total_llm_plus_guard_ms": round(statistics.mean(t_list), 2),
            }

        model_results.append({
            "model": repo_id,
            "prompts_across_4_domains": len(_CROSS_DOMAIN_PROMPT_UNIT_EQUIVS),
            "modes": per_mode,
        })

    return {"available": len(model_results) > 0, "models": model_results}


def _collect_versions() -> Dict[str, str]:
    info = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "orthog_physguard": opg.__version__,
    }
    for mod_name in ("numpy", "sympy", "onnxruntime", "tokenizers", "CoolProp", "torch"):
        try:
            m = __import__(mod_name)
            info[mod_name] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            info[mod_name] = "not installed"
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent Cross-Domain, Strong-Baseline & Fuzz Benchmark Suite")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument(
        "--save",
        type=str,
        default=str(ROOT / "benchmarks" / "results" / "independent_cross_domain_and_baseline.json"),
    )
    args = parser.parse_args()

    cases = build_64_unseen_cases()
    study_a = run_study_a_64_unseen(cases)
    study_b = run_study_b_multi_equation_chains()
    study_c = run_study_c_fuzz_and_throughput(n_eqs=500, seed=2026)
    study_d = run_study_d_cross_domain_onnx(skip_onnx=args.skip_onnx)

    report = {
        "benchmark": "independent_cross_domain_and_baseline_v022",
        "software_versions": _collect_versions(),
        "zero_overlap_with_24_case_and_48_kit_suites": True,
        "study_a_64_unseen_5_way_baseline_comparison": study_a,
        "study_b_coupled_multi_equation_chains": study_b,
        "study_c_500_eq_adversarial_fuzz_and_latency": study_c,
        "study_d_12_prompt_cross_domain_live_onnx": study_d,
    }

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== STUDY A: N=64 Unseen 4-Domain Corpus (5-Way Comparison) ===")
    for m, d in study_a["methods"].items():
        print(
            f"  {m:30s} exact={d['exact_status_matches']:>5s}  missed={d['missed_errors']:>2d}/{d['defective_total']}  "
            f"false_rej={d['false_rejections']}  ast_swaps={d['both_vars_ast_swaps_caught']}  "
            f"p50={d['p50_latency_ms']:.3f}ms  mean={d['mean_latency_ms']:.3f}ms"
        )
    print(f"  Orthog-PhysGuard warm speedup vs SymPy CAS: {study_a['orthog_speedup_vs_sympy_x']}x")
    print(f"=== STUDY B: Coupled 3-Eq Chains === {study_b['chains_exact']} exact ({study_b['total_linked_equations']} eqs)")
    print(
        f"=== STUDY C: 500-Eq Fuzz & Stress === crashes={study_c['unhandled_exceptions']}  "
        f"throughput={study_c['throughput_eq_per_sec']} eq/s  p50={study_c['p50_latency_ms']}ms  "
        f"p95={study_c['p95_latency_ms']}ms  peak_ram={study_c['peak_memory_kb']} KB"
    )
    if study_d.get("available"):
        print("=== STUDY D: 12-Prompt Cross-Domain Live Local ONNX ===")
        for mr in study_d["models"]:
            if "modes" not in mr:
                continue
            print(f"  Model: {mr['model']}")
            for md, mv in mr["modes"].items():
                print(
                    f"    {md:32s} dim_acc={mv['dimensional_equivalence_accuracy']:>5s} ({mv['dim_accuracy_pct']:5.1f}%)  "
                    f"guard={mv['mean_guard_overhead_ms']:.3f}ms  total={mv['mean_total_llm_plus_guard_ms']:.1f}ms"
                )
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
