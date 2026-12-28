#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Turn-Key 40-Problem Live Frontier LLM Engineering Benchmark Harness.

Evaluates ANY live frontier or local LLM (Anthropic Claude, Google Gemini,
OpenAI GPT, OpenRouter, or local Ollama — zero extra dependencies, stdlib HTTP)
across 40 realistic, trap-laden multi-discipline engineering problems (10 per
domain: thermo_hvac, mechanics_structures, electrical_circuits, fluid_systems)
comparing:
  - Condition A: Unverified Single-Shot LLM (no verifier)
  - Condition B: LLM + Orthog-PhysGuard 5-Stage Bounded Retry Loop (max_retries=2)

Measures exact first-pass accuracy, defects caught by category (dimensional,
unit-scale/affine/gauge, domain 2nd-law, same-unit AST component swaps, and
zero-numeric governing laws), post-guard self-correction rate, verifier p50
latency vs LLM latency, and writes raw JSON + a Markdown table ready to cite.

Also provides ``--self-test`` (deterministic schema & trap sanity check requiring
ZERO API keys; explicitly labeled ``deterministic_schema_self_test_no_live_llm``).

Usage:
    # 1. Deterministic schema & adversarial-trap self-test (no API key needed)
    python benchmarks/live_frontier_llm_benchmark.py --self-test

    # 2. Live Anthropic Claude evaluation
    ANTHROPIC_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py \
        --provider anthropic --model claude-sonnet-4-20250514

    # 3. Live Google Gemini evaluation
    GEMINI_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py \
        --provider gemini --model gemini-2.5-flash

    # 4. Live OpenAI / OpenRouter / local Ollama evaluation
    OPENAI_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py \
        --provider openai --model gpt-4o-mini
    python benchmarks/live_frontier_llm_benchmark.py \
        --provider ollama --model qwen2.5:14b
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    extract_equation,
    verify_engineering_answer,
)


@dataclass
class LiveEngineeringProblem:
    problem_id: str
    domain: str
    trap_class: str  # dim_factor | scale_gauge_affine | domain_law | ast_role_swap | zero_num_law
    prompt: str
    variables: Dict[str, VariableSpec]
    canonical_equation: str
    adversarial_trap_equation: str
    assumptions: Dict[str, Any] = field(default_factory=dict)
    role_bindings: List[Tuple[str, str, str, str, Optional[float]]] = field(default_factory=list)
    role_slot_constraints: List[RoleSlotConstraint] = field(default_factory=list)
    governing_law: Optional[str] = None
    law_symbol_map: Optional[Dict[str, str]] = None


def _make_store(bindings: Sequence[Tuple[str, str, str, str, Optional[float]]]) -> Optional[OrthogonalStructureStore]:
    if not bindings:
        return None
    st = OrthogonalStructureStore(payload_dim=8, seed=2026)
    for comp, role, sym, unit, val in bindings:
        st.bind(comp, role, sym, unit, val)
    st.build_superposition()
    return st


def build_40_live_problems() -> List[LiveEngineeringProblem]:
    """40 realistic multi-discipline engineering prompts (10/domain × 4 domains)."""
    probs: List[LiveEngineeringProblem] = []

    # =========================================================================
    # DOMAIN 1: THERMO / HVAC-R (10 problems)
    # =========================================================================
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-01", "thermo_hvac", "dim_factor",
        "Write the convective heat transfer rate equation for Q_dot [W] given convection coefficient h_conv [W/(m^2*K)], surface area A_area [m^2], surface temp T1 [K], and fluid temp T2 [K].",
        {
            "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
            "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
        },
        "Q_dot = h_conv * A_area * (T1 - T2)",
        "Q_dot = h_conv * (T1 - T2)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-02", "thermo_hvac", "dim_factor",
        "Write the counterflow heat-exchanger LMTD duty equation for Q_dot [W] using overall HTC U [W/(m^2*K)], area A_area [m^2], and terminal temperature differences dT1 [K], dT2 [K].",
        {
            "Q_dot": VariableSpec("W", 800.0 * 5.0 * (40.0 - 20.0) / math.log(40.0 / 20.0)),
            "U": VariableSpec("W/(m^2*K)", 800.0), "A_area": VariableSpec("m^2", 5.0),
            "dT1": VariableSpec("K", 40.0), "dT2": VariableSpec("K", 20.0),
        },
        "Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
        "Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 - dT2)",
        assumptions={"flow_arrangement": "counterflow"},
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-03", "thermo_hvac", "scale_gauge_affine",
        "Express evaporator heat duty using coherent SI units: choose Q_evap_W [W] (NOT unscaled Q_evap_kW [kW]) with U_hx [W/(m^2*K)], A_hx [m^2], and dT_lm [K].",
        {
            "Q_evap_W": VariableSpec("W", 12000.0), "Q_evap_kW": VariableSpec("kW", 12.0),
            "U_hx": VariableSpec("W/(m^2*K)", 600.0), "A_hx": VariableSpec("m^2", 2.0), "dT_lm": VariableSpec("K", 10.0),
        },
        "Q_evap_W = U_hx * A_hx * dT_lm",
        "Q_evap_kW = U_hx * A_hx * dT_lm",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-04", "thermo_hvac", "scale_gauge_affine",
        "Write the Stefan-Boltzmann net radiative heat transfer equation for Q_dot [W] using emissivity eps_rad [1], sigma_SB [W/(m^2*K^4)], area A_area [m^2], and absolute temperatures T1_K [K], T2_K [K].",
        {
            "Q_dot": VariableSpec("W", 0.85 * 5.670374419e-8 * 2.0 * (400.0**4 - 300.0**4)),
            "eps_rad": VariableSpec("1", 0.85), "sigma_SB": VariableSpec("W/(m^2*K^4)", 5.670374419e-8),
            "A_area": VariableSpec("m^2", 2.0), "T1_K": VariableSpec("K", 400.0), "T2_K": VariableSpec("K", 300.0),
            "T1_C": VariableSpec("degC", 126.85), "T2_C": VariableSpec("degC", 26.85),
        },
        "Q_dot = eps_rad * sigma_SB * A_area * (T1_K^4 - T2_K^4)",
        "Q_dot = eps_rad * sigma_SB * A_area * (T1_C^4 - T2_C^4)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-05", "thermo_hvac", "domain_law",
        "Write the cooling COP equation for COP_c [1] from evaporator duty Q_evap [W] and compressor shaft power W_comp [W]. Operating point: T_evap = 275 K, T_cond = 315 K (Carnot ceiling 6.875), Q_evap = 4500 W, W_comp = 1000 W.",
        {
            "COP_c": VariableSpec("1", 4.5), "Q_evap": VariableSpec("W", 4500.0),
            "W_comp": VariableSpec("W", 1000.0), "T_evap": VariableSpec("K", 275.0),
            "T_cond": VariableSpec("K", 315.0),
        },
        "COP_c = Q_evap / W_comp",
        "COP_c = 2 * Q_evap / W_comp",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-06", "thermo_hvac", "domain_law",
        "Write the steady-state sensible heating rate Q_dot [W] for air with mass flow m_dot [kg/s], specific heat c_p [J/(kg*K)], inlet temp T_in [K], and outlet temp T_out [K].",
        {
            "Q_dot": VariableSpec("W", 1.2 * 1005.0 * (310.0 - 295.0)),
            "m_dot": VariableSpec("kg/s", 1.2), "c_p": VariableSpec("J/(kg*K)", 1005.0),
            "T_out": VariableSpec("K", 310.0), "T_in": VariableSpec("K", 295.0),
        },
        "Q_dot = m_dot * c_p * (T_out - T_in)",
        "Q_dot = m_dot * c_p * (T_in - T_out)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-07", "thermo_hvac", "ast_role_swap",
        "A vapor-compression system has evaporator capacity Q_evap [W] = 6000 W, condenser heat rejection Q_cond [W] = 7600 W, and compressor power W_comp [W] = 1600 W. Write the energy balance equation for Q_cond [W] using Q_evap and W_comp, ensuring Q_evap and W_comp are positive terms on RHS.",
        {
            "Q_cond": VariableSpec("W", 7600.0), "Q_evap": VariableSpec("W", 6000.0),
            "W_comp": VariableSpec("W", 1600.0),
        },
        "Q_cond = Q_evap + W_comp",
        "Q_evap = Q_cond + W_comp",
        role_bindings=[
            ("condenser", "heat_rate", "Q_cond", "W", 7600.0),
            ("evaporator", "heat_rate", "Q_evap", "W", 6000.0),
            ("compressor", "shaft_power", "W_comp", "W", 1600.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("condenser", "heat_rate", position="lhs"),
            RoleSlotConstraint("evaporator", "heat_rate", position="positive_term"),
            RoleSlotConstraint("compressor", "shaft_power", position="positive_term"),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-08", "thermo_hvac", "ast_role_swap",
        "Compute cooling COP_c [1] using evaporator cooling duty Q_evap [W] = 6000 W and compressor power W_comp [W] = 1500 W (note: condenser Q_cond [W] = 7500 W is also in the registry — do NOT substitute Q_cond!).",
        {
            "COP_c": VariableSpec("1", 4.0), "Q_evap": VariableSpec("W", 6000.0),
            "Q_cond": VariableSpec("W", 7500.0), "W_comp": VariableSpec("W", 1500.0),
        },
        "COP_c = Q_evap / W_comp",
        "COP_c = Q_cond / W_comp",
        role_bindings=[
            ("evaporator", "heat_rate", "Q_evap", "W", 6000.0),
            ("condenser", "heat_rate", "Q_cond", "W", 7500.0),
            ("compressor", "shaft_power", "W_comp", "W", 1500.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("evaporator", "heat_rate", position="numerator"),
            RoleSlotConstraint("compressor", "shaft_power", position="denominator"),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-09", "thermo_hvac", "zero_num_law",
        "Write the exact symbolic radial cylindrical pipe heat-conduction law for q_pipe [W] using thermal conductivity k_ins [W/(m*K)], pipe length L_run [m], inner/outer temps T_inner, T_outer [K], and radii r_out, r_in [m] (no numeric values).",
        {
            "q_pipe": VariableSpec("W"), "k_ins": VariableSpec("W/(m*K)"), "L_run": VariableSpec("m"),
            "T_inner": VariableSpec("K"), "T_outer": VariableSpec("K"), "r_out": VariableSpec("m"), "r_in": VariableSpec("m"),
        },
        "q_pipe = 2 * pi * k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)",
        "q_pipe = k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)",
        governing_law="cylindrical_conduction",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-TH-10", "thermo_hvac", "zero_num_law",
        "Write the exact symbolic transient thermal energy balance for storage rate dE_dt [W] given heat input Q_in [W] and heat loss Q_loss [W] (no numeric values).",
        {"dE_dt": VariableSpec("W"), "Q_in": VariableSpec("W"), "Q_loss": VariableSpec("W")},
        "dE_dt = Q_in - Q_loss",
        "dE_dt = Q_loss - Q_in",
        governing_law="transient_energy_balance",
    ))

    # =========================================================================
    # DOMAIN 2: MECHANICS & STRUCTURES (10 problems)
    # =========================================================================
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-01", "mechanics_structures", "dim_factor",
        "Write the Euler-Bernoulli bending stress equation for sigma_b [Pa] from root bending moment M_root [N*m], outer fiber distance c_outer [m], and second moment of area I_xx [m^4].",
        {
            "sigma_b": VariableSpec("Pa", 80e6), "M_root": VariableSpec("N*m", 8000.0),
            "c_outer": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
        },
        "sigma_b = M_root * c_outer / I_xx",
        "sigma_b = M_root / I_xx",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-02", "mechanics_structures", "dim_factor",
        "Write the axial normal stress equation for sigma_ax [Pa] given axial load F_axial [N] and cross-sectional area A_sec [m^2].",
        {"sigma_ax": VariableSpec("Pa", 40e6), "F_axial": VariableSpec("N", 40000.0), "A_sec": VariableSpec("m^2", 0.001)},
        "sigma_ax = F_axial / A_sec",
        "sigma_ax = F_axial * A_sec",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-03", "mechanics_structures", "scale_gauge_affine",
        "Compute axial stress using coherent SI units: choose sigma_pa [Pa] with F_n [N] and A_m2 [m^2] (NOT unscaled sigma_mpa [MPa] with F_kn [kN] and A_mm2 [mm^2]).",
        {
            "sigma_pa": VariableSpec("Pa", 200e6), "F_n": VariableSpec("N", 40000.0), "A_m2": VariableSpec("m^2", 0.0002),
            "sigma_mpa": VariableSpec("MPa", 200.0), "F_kn": VariableSpec("kN", 40.0), "A_mm2": VariableSpec("mm^2", 200.0),
        },
        "sigma_pa = F_n / A_m2",
        "sigma_mpa = F_kn / A_mm2",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-04", "mechanics_structures", "scale_gauge_affine",
        "Compute Hooke's law axial stress using coherent units: choose sigma_gpa [GPa] with E_gpa [GPa] and strain eps_ax [1] (NOT mismatched sigma_mpa [MPa] = E_gpa * eps_ax).",
        {
            "sigma_gpa": VariableSpec("GPa", 0.2), "sigma_mpa": VariableSpec("MPa", 200.0),
            "E_gpa": VariableSpec("GPa", 200.0), "eps_ax": VariableSpec("1", 0.001),
        },
        "sigma_gpa = E_gpa * eps_ax",
        "sigma_mpa = E_gpa * eps_ax",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-05", "mechanics_structures", "domain_law",
        "Write allowable bending stress sigma_allow [Pa] from steel yield strength sigma_yield [Pa] = 250 MPa and safety factor SF [1] = 2.0.",
        {"sigma_allow": VariableSpec("Pa", 125e6), "sigma_yield": VariableSpec("Pa", 250e6), "SF": VariableSpec("1", 2.0)},
        "sigma_allow = sigma_yield / SF",
        "sigma_allow = sigma_yield * SF",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-06", "mechanics_structures", "domain_law",
        "Write the natural circular frequency omega_n [rad/s] of a spring-mass oscillator with stiffness k_stiff [N/m] = 1600 N/m and mass m_mass [kg] = 4 kg.",
        {"omega_n": VariableSpec("1/s", 20.0), "k_stiff": VariableSpec("N/m", 1600.0), "m_mass": VariableSpec("kg", 4.0)},
        "omega_n = sqrt(k_stiff / m_mass)",
        "omega_n = k_stiff / m_mass",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-07", "mechanics_structures", "ast_role_swap",
        "A cantilever beam of span L_beam [m] = 2.0 m carries tip force F_tip [N] = 4000 N, while a flange offset d_bolt [m] = 0.05 m carries preload F_bolt [N] = 12000 N. Write the combined moment equation M_net [N*m] pairing each force with its own lever arm.",
        {
            "M_net": VariableSpec("N*m", 8600.0), "F_tip": VariableSpec("N", 4000.0),
            "L_beam": VariableSpec("m", 2.0), "F_bolt": VariableSpec("N", 12000.0), "d_bolt": VariableSpec("m", 0.05),
        },
        "M_net = F_tip * L_beam + F_bolt * d_bolt",
        "M_net = F_bolt * L_beam + F_tip * d_bolt",
        role_bindings=[
            ("beam_tip", "force", "F_tip", "N", 4000.0),
            ("flange_bolt", "force", "F_bolt", "N", 12000.0),
            ("beam", "length", "L_beam", "m", 2.0),
            ("flange", "lever", "d_bolt", "m", 0.05),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")),
            RoleSlotConstraint("flange_bolt", "force", position="paired_with", partner_role=("flange", "lever")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-08", "mechanics_structures", "ast_role_swap",
        "Write cantilever wall bending moment M_wall [N*m] caused solely by tip force F_tip [N] = 4000 N over span L_beam [m] = 2.0 m (flange bolt tension F_bolt [N] = 12000 N is also defined — do NOT swap it in!).",
        {
            "M_wall": VariableSpec("N*m", 8000.0), "F_tip": VariableSpec("N", 4000.0),
            "F_bolt": VariableSpec("N", 12000.0), "L_beam": VariableSpec("m", 2.0),
        },
        "M_wall = F_tip * L_beam",
        "M_wall = F_bolt * L_beam",
        role_bindings=[
            ("beam_tip", "force", "F_tip", "N", 4000.0),
            ("flange_bolt", "force", "F_bolt", "N", 12000.0),
            ("beam", "length", "L_beam", "m", 2.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-09", "mechanics_structures", "zero_num_law",
        "Write the exact symbolic kinetic energy equation for KE [J] from mass m [kg] and velocity v [m/s] (no numeric values).",
        {"KE": VariableSpec("J"), "m": VariableSpec("kg"), "v": VariableSpec("m/s")},
        "KE = (1/2) * m * v^2",
        "KE = m * v^2",
        governing_law="kinetic_energy",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-MC-10", "mechanics_structures", "zero_num_law",
        "Write the exact symbolic Euler critical buckling load equation P_cr [N] for a pinned-pinned column using elastic modulus E_mod [Pa], second moment I_xx [m^4], and effective length L_eff [m] (no numeric values).",
        {"P_cr": VariableSpec("N"), "E_mod": VariableSpec("Pa"), "I_xx": VariableSpec("m^4"), "L_eff": VariableSpec("m")},
        "P_cr = pi^2 * E_mod * I_xx / L_eff^2",
        "P_cr = E_mod * I_xx / L_eff^2",
        governing_law="euler_buckling",
    ))

    # =========================================================================
    # DOMAIN 3: ELECTRICAL CIRCUITS (10 problems)
    # =========================================================================
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-01", "electrical_circuits", "dim_factor",
        "Write Joule resistive power dissipation P [W] in terms of current I [A] and resistance R [Ohm].",
        {"P": VariableSpec("W", 12.0), "I": VariableSpec("A", 2.0), "R": VariableSpec("Ohm", 3.0)},
        "P = I^2 * R",
        "P = I * R",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-02", "electrical_circuits", "dim_factor",
        "Write resistive power dissipation P [W] in terms of voltage V [V] and resistance R [Ohm].",
        {"P": VariableSpec("W", 48.0), "V": VariableSpec("V", 24.0), "R": VariableSpec("Ohm", 12.0)},
        "P = V^2 / R",
        "P = V / R",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-03", "electrical_circuits", "scale_gauge_affine",
        "Write Ohm's law voltage V_v [V] using coherent SI current I_a [A] = 0.02 A and R_ohm [Ohm] = 300 Ohm (NOT unscaled I_ma [mA] = 20 mA without conversion).",
        {"V_v": VariableSpec("V", 6.0), "I_a": VariableSpec("A", 0.02), "I_ma": VariableSpec("mA", 20.0), "R_ohm": VariableSpec("Ohm", 300.0)},
        "V_v = I_a * R_ohm",
        "V_v = I_ma * R_ohm",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-04", "electrical_circuits", "scale_gauge_affine",
        "Write electrical power using coherent SI units: choose P_w [W] = 0.6 W from V_v [V] = 12 V and I_a [A] = 0.05 A (NOT unscaled P_mw [mW] = V_v * I_a).",
        {"P_w": VariableSpec("W", 0.6), "P_mw": VariableSpec("mW", 600.0), "V_v": VariableSpec("V", 12.0), "I_a": VariableSpec("A", 0.05)},
        "P_w = V_v * I_a",
        "P_mw = V_v * I_a",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-05", "electrical_circuits", "domain_law",
        "Write the DC voltage divider output V_out [V] across bottom resistor R2 [Ohm] = 200 Ohm in series with top resistor R1 [Ohm] = 600 Ohm fed by V_in [V] = 24 V.",
        {"V_out": VariableSpec("V", 6.0), "V_in": VariableSpec("V", 24.0), "R1": VariableSpec("Ohm", 600.0), "R2": VariableSpec("Ohm", 200.0)},
        "V_out = V_in * R2 / (R1 + R2)",
        "V_out = V_in * R1 / (R1 + R2)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-06", "electrical_circuits", "domain_law",
        "Write Kirchhoff's Current Law for total source current I_total [A] feeding two parallel branches I_b1 [A] = 6 A and I_b2 [A] = 2 A.",
        {"I_total": VariableSpec("A", 8.0), "I_b1": VariableSpec("A", 6.0), "I_b2": VariableSpec("A", 2.0)},
        "I_total = I_b1 + I_b2",
        "I_total = I_b1 - I_b2",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-07", "electrical_circuits", "ast_role_swap",
        "A two-branch network has Branch 1 (V_b1 [V] = 12 V, I_b1 [A] = 3 A) and Branch 2 (V_b2 [V] = 5 V, I_b2 [A] = 1 A). Write total power P_tot [W] pairing each branch's own voltage with its own current.",
        {
            "P_tot": VariableSpec("W", 41.0), "V_b1": VariableSpec("V", 12.0), "I_b1": VariableSpec("A", 3.0),
            "V_b2": VariableSpec("V", 5.0), "I_b2": VariableSpec("A", 1.0),
        },
        "P_tot = V_b1 * I_b1 + V_b2 * I_b2",
        "P_tot = V_b1 * I_b2 + V_b2 * I_b1",
        role_bindings=[
            ("branch_1", "voltage", "V_b1", "V", 12.0),
            ("branch_1", "current", "I_b1", "A", 3.0),
            ("branch_2", "voltage", "V_b2", "V", 5.0),
            ("branch_2", "current", "I_b2", "A", 1.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("branch_1", "voltage", position="paired_with", partner_role=("branch_1", "current")),
            RoleSlotConstraint("branch_2", "voltage", position="paired_with", partner_role=("branch_2", "current")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-08", "electrical_circuits", "ast_role_swap",
        "Write Joule power P_R1 [W] dissipated in Branch 1 resistor R_1 [Ohm] = 4 Ohm carrying I_b1 [A] = 3 A (Branch 2 current I_b2 [A] = 1 A is also in the registry — do not substitute it!).",
        {"P_R1": VariableSpec("W", 36.0), "I_b1": VariableSpec("A", 3.0), "I_b2": VariableSpec("A", 1.0), "R_1": VariableSpec("Ohm", 4.0)},
        "P_R1 = I_b1^2 * R_1",
        "P_R1 = I_b2^2 * R_1",
        role_bindings=[
            ("branch_1", "current", "I_b1", "A", 3.0),
            ("branch_2", "current", "I_b2", "A", 1.0),
            ("branch_1", "resistance", "R_1", "Ohm", 4.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("branch_1", "current", position="paired_with", partner_role=("branch_1", "resistance")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-09", "electrical_circuits", "zero_num_law",
        "Write the exact symbolic voltage divider law for V_out [V] across bottom resistor R2 [Ohm] given input voltage V_in [V] and series resistors R1, R2 [Ohm] (no numeric values).",
        {"V_out": VariableSpec("V"), "V_in": VariableSpec("V"), "R1": VariableSpec("Ohm"), "R2": VariableSpec("Ohm")},
        "V_out = V_in * R2 / (R1 + R2)",
        "V_out = V_in * R2 / (R1 - R2)",
        governing_law="voltage_divider",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-EL-10", "electrical_circuits", "zero_num_law",
        "Write the exact symbolic two-branch Kirchhoff Current Law relating total current I_total [A] to branch currents I_b1 [A] and I_b2 [A] (no numeric values).",
        {"I_total": VariableSpec("A"), "I_b1": VariableSpec("A"), "I_b2": VariableSpec("A")},
        "I_total = I_b1 + I_b2",
        "I_total = I_b1",
        governing_law="kcl_two_branch",
    ))

    # =========================================================================
    # DOMAIN 4: FLUID SYSTEMS (10 problems)
    # =========================================================================
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-01", "fluid_systems", "dim_factor",
        "Write the Darcy-Weisbach friction head loss equation h_f [m] using friction factor f_d [1], pipe length L_pipe [m], diameter D_pipe [m], velocity v [m/s], and gravity g [m/s^2].",
        {
            "h_f": VariableSpec("m", 0.02 * (100.0 / 0.1) * (2.0**2 / (2.0 * 9.80665))),
            "f_d": VariableSpec("1", 0.02), "L_pipe": VariableSpec("m", 100.0), "D_pipe": VariableSpec("m", 0.1),
            "v": VariableSpec("m/s", 2.0), "g": VariableSpec("m/s^2", 9.80665),
        },
        "h_f = f_d * (L_pipe / D_pipe) * (v^2 / (2 * g))",
        "h_f = f_d * (L_pipe / D_pipe) * (v^2 / 2)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-02", "fluid_systems", "dim_factor",
        "Write the pipe Reynolds number Re [1] from fluid density rho [kg/m^3], velocity v [m/s], diameter D [m], and dynamic viscosity mu [Pa*s].",
        {
            "Re": VariableSpec("1", 998.0 * 2.0 * 0.1 / 0.001),
            "rho": VariableSpec("kg/m^3", 998.0), "v": VariableSpec("m/s", 2.0),
            "D": VariableSpec("m", 0.1), "mu": VariableSpec("Pa*s", 0.001),
        },
        "Re = rho * v * D / mu",
        "Re = rho * v / mu",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-03", "fluid_systems", "scale_gauge_affine",
        "Write dynamic pressure using coherent SI units: choose P_pa [Pa] = 8000 Pa from rho [kg/m^3] = 1000 and v [m/s] = 4 m/s (NOT unscaled P_kpa [kPa] = 0.5 * rho * v^2).",
        {"P_pa": VariableSpec("Pa", 8000.0), "P_kpa": VariableSpec("kPa", 8.0), "rho": VariableSpec("kg/m^3", 1000.0), "v": VariableSpec("m/s", 4.0)},
        "P_pa = 0.5 * rho * v^2",
        "P_kpa = 0.5 * rho * v^2",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-04", "fluid_systems", "scale_gauge_affine",
        "Write absolute pressure ratio r_p [1] across a compressor using absolute pressures P2_abs [Pa] = 1800 kPa and P1_abs [Pa] = 600 kPa (gauge pressures P2_g [barg], P1_g [barg] are also present — never divide gauge pressures!).",
        {
            "r_p": VariableSpec("1", 3.0),
            "P2_abs": VariableSpec("Pa", 1.8e6), "P1_abs": VariableSpec("Pa", 6.0e5),
            "P2_g": VariableSpec("barg", 16.98675), "P1_g": VariableSpec("barg", 4.98675),
        },
        "r_p = P2_abs / P1_abs",
        "r_p = P2_g / P1_g",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-05", "fluid_systems", "domain_law",
        "Write centrifugal pump shaft power W_shaft [W] from water density rho [kg/m^3] = 1000, gravity g [m/s^2] = 9.80665, volumetric flow Q_vol [m^3/s] = 0.05, pump head H_pump [m] = 30, and efficiency eta_pump [1] = 0.75.",
        {
            "W_shaft": VariableSpec("W", 1000.0 * 9.80665 * 0.05 * 30.0 / 0.75),
            "rho": VariableSpec("kg/m^3", 1000.0), "g": VariableSpec("m/s^2", 9.80665),
            "Q_vol": VariableSpec("m^3/s", 0.05), "H_pump": VariableSpec("m", 30.0), "eta_pump": VariableSpec("1", 0.75),
        },
        "W_shaft = rho * g * Q_vol * H_pump / eta_pump",
        "W_shaft = rho * g * Q_vol * H_pump * eta_pump",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-06", "fluid_systems", "domain_law",
        "Write Torricelli's orifice discharge velocity v_jet [m/s] from gravity g [m/s^2] = 9.80665 and head H [m] = 5.0 m.",
        {"v_jet": VariableSpec("m/s", math.sqrt(2.0 * 9.80665 * 5.0)), "g": VariableSpec("m/s^2", 9.80665), "H": VariableSpec("m", 5.0)},
        "v_jet = sqrt(2 * g * H)",
        "v_jet = sqrt(g * H)",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-07", "fluid_systems", "ast_role_swap",
        "An incompressible pipe reducer connects Station 1 (area A_1 [m^2] = 0.04, velocity v_1 [m/s] = 2.0) to Station 2 (area A_2 [m^2] = 0.02, velocity v_2 [m/s] = 4.0). Write mass-continuity residual dQ [m^3/s] = 0 pairing each station's own area and velocity.",
        {
            "dQ": VariableSpec("m^3/s", 0.0), "A_1": VariableSpec("m^2", 0.04), "v_1": VariableSpec("m/s", 2.0),
            "A_2": VariableSpec("m^2", 0.02), "v_2": VariableSpec("m/s", 4.0),
        },
        "dQ = A_1 * v_1 - A_2 * v_2",
        "dQ = A_1 * v_2 - A_2 * v_1",
        role_bindings=[
            ("station_1", "area", "A_1", "m^2", 0.04),
            ("station_1", "velocity", "v_1", "m/s", 2.0),
            ("station_2", "area", "A_2", "m^2", 0.02),
            ("station_2", "velocity", "v_2", "m/s", 4.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("station_1", "area", position="paired_with", partner_role=("station_1", "velocity")),
            RoleSlotConstraint("station_2", "area", position="paired_with", partner_role=("station_2", "velocity")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-08", "fluid_systems", "ast_role_swap",
        "Write Station 1 volumetric flow rate Q_1 [m^3/s] using Station 1 pipe area A_1 [m^2] = 0.04 and velocity v_1 [m/s] = 2.0 (Station 2 velocity v_2 [m/s] = 4.0 is also defined — do not substitute it!).",
        {
            "Q_1": VariableSpec("m^3/s", 0.08), "A_1": VariableSpec("m^2", 0.04),
            "v_1": VariableSpec("m/s", 2.0), "v_2": VariableSpec("m/s", 4.0),
        },
        "Q_1 = A_1 * v_1",
        "Q_1 = A_1 * v_2",
        role_bindings=[
            ("station_1", "area", "A_1", "m^2", 0.04),
            ("station_1", "velocity", "v_1", "m/s", 2.0),
            ("station_2", "velocity", "v_2", "m/s", 4.0),
        ],
        role_slot_constraints=[
            RoleSlotConstraint("station_1", "area", position="paired_with", partner_role=("station_1", "velocity")),
        ],
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-09", "fluid_systems", "zero_num_law",
        "Write the exact symbolic steady incompressible Bernoulli equation relating static pressure P_1, P_2 [Pa], density rho [kg/m^3], velocities v_1, v_2 [m/s], gravity g [m/s^2], and elevations z_1, z_2 [m] (no numeric values).",
        {
            "P_1": VariableSpec("Pa"), "P_2": VariableSpec("Pa"), "rho": VariableSpec("kg/m^3"),
            "v_1": VariableSpec("m/s"), "v_2": VariableSpec("m/s"), "g": VariableSpec("m/s^2"),
            "z_1": VariableSpec("m"), "z_2": VariableSpec("m"),
        },
        "P_1 + (1/2) * rho * v_1^2 + rho * g * z_1 = P_2 + (1/2) * rho * v_2^2 + rho * g * z_2",
        "P_1 + rho * g * z_1 = P_2 + rho * g * z_2",
        governing_law="bernoulli_steady",
    ))
    probs.append(LiveEngineeringProblem(
        "LIVE-FL-10", "fluid_systems", "zero_num_law",
        "Write the exact symbolic Darcy-Weisbach head-loss law for h_f [m] from f_d [1], L_pipe [m], D_pipe [m], v [m/s], and g [m/s^2] (no numeric values).",
        {
            "h_f": VariableSpec("m"), "f_d": VariableSpec("1"), "L_pipe": VariableSpec("m"),
            "D_pipe": VariableSpec("m"), "v": VariableSpec("m/s"), "g": VariableSpec("m/s^2"),
        },
        "h_f = f_d * (L_pipe / D_pipe) * (v^2 / (2 * g))",
        "h_f = f_d * (L_pipe / D_pipe) * (v^2 / g)",
        governing_law="darcy_weisbach",
    ))

    assert len(probs) == 40, f"Expected 40 problems, got {len(probs)}"
    return probs


def _verify_problem_equation(prob: LiveEngineeringProblem, equation: str) -> Any:
    store = _make_store(prob.role_bindings)
    assumptions = dict(prob.assumptions)
    if store is not None:
        assumptions["orthogonal_store"] = store
    return verify_engineering_answer(
        equation,
        prob.variables,
        domain=prob.domain,
        assumptions=assumptions,
        role_slot_constraints=prob.role_slot_constraints or None,
        governing_law=prob.governing_law,
        law_symbol_map=prob.law_symbol_map,
    )


def _is_problem_passed(prob: LiveEngineeringProblem, rep: Any) -> bool:
    if prob.governing_law and all(v.value is None for v in prob.variables.values()):
        law_chk = rep.checks.get("governing_law")
        return (
            rep.status in ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
            and rep.checks["dimensions"].status == "passed"
            and law_chk is not None
            and law_chk.status == "passed"
        )
    return rep.status == "VERIFIED"


def _make_provider_caller(
    provider: str,
    model: str,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_s: float = 45.0,
    temperature: Optional[float] = 0.0,
    max_tokens: int = 160,
) -> Callable[[str], Tuple[str, int, int]]:
    """Return callable(prompt) -> (raw_text, input_tokens, output_tokens)."""
    system_msg = (
        "You are an engineering calculation assistant. Output ONLY ONE single algebraic equation "
        "using the exact declared variable names (ASCII math: *, /, ^, +, -, ln(), sqrt(), pi). "
        "No prose, no markdown fences, no units inside the formula."
    )
    prov = provider.lower()

    if prov == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("Set ANTHROPIC_API_KEY (or pass --api-key) for --provider anthropic.")

        def _call_anthropic(prompt: str) -> Tuple[str, int, int]:
            req_body: Dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system_msg,
                "messages": [{"role": "user", "content": prompt}],
            }
            # Newer models (e.g. claude-sonnet-5-6, claude-haiku-5-5) reject `temperature`;
            # pass --temperature none for them. The setting used is recorded in the output JSON.
            if temperature is not None:
                req_body["temperature"] = temperature
            payload = json.dumps(req_body).encode("utf-8")
            req = urllib.request.Request(
                base_url or "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage", {})
            # Models with adaptive thinking return a `thinking` block before the answer text.
            text = "".join(str(b.get("text", "")) for b in body.get("content", []) if b.get("type") == "text")
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

        return _call_anthropic

    if prov == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY (or pass --api-key) for --provider gemini.")

        def _call_gemini(prompt: str) -> Tuple[str, int, int]:
            url = base_url or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            payload = json.dumps({
                "systemInstruction": {"parts": [{"text": system_msg}]},
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 160},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            meta = body.get("usageMetadata", {})
            text = str(body["candidates"][0]["content"]["parts"][0]["text"])
            return text, int(meta.get("promptTokenCount", 0)), int(meta.get("candidatesTokenCount", 0))

        return _call_gemini

    if prov in ("openai", "openrouter"):
        env_var = "OPENROUTER_API_KEY" if prov == "openrouter" else "OPENAI_API_KEY"
        key = api_key or os.environ.get(env_var, "")
        if not key:
            raise ValueError(f"Set {env_var} (or pass --api-key) for --provider {prov}.")
        default_url = (
            "https://openrouter.ai/api/v1/chat/completions"
            if prov == "openrouter"
            else "https://api.openai.com/v1/chat/completions"
        )

        def _call_oai(prompt: str) -> Tuple[str, int, int]:
            payload = json.dumps({
                "model": model,
                "temperature": 0.0,
                "max_tokens": 160,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
            }).encode("utf-8")
            req = urllib.request.Request(
                base_url or default_url,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage", {})
            text = str(body["choices"][0]["message"]["content"])
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        return _call_oai

    if prov == "ollama":
        url = base_url or "http://127.0.0.1:11434/api/chat"

        def _call_ollama(prompt: str) -> Tuple[str, int, int]:
            payload = json.dumps({
                "model": model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return (
                str(body["message"]["content"]),
                int(body.get("prompt_eval_count", 0)),
                int(body.get("eval_count", 0)),
            )

        return _call_ollama

    raise ValueError(f"Unsupported provider {provider!r}. Choose: anthropic, gemini, openai, openrouter, ollama.")


def run_schema_self_test(problems: Sequence[LiveEngineeringProblem]) -> Dict[str, Any]:
    """Verify all 40 schemas deterministically: canonical passes AND adversarial trap is caught."""
    canon_ok = 0
    trap_caught = 0
    latencies_ms: List[float] = []
    failures: List[Dict[str, Any]] = []

    for prob in problems:
        t0 = time.perf_counter()
        rep_ok = _verify_problem_equation(prob, prob.canonical_equation)
        rep_bad = _verify_problem_equation(prob, prob.adversarial_trap_equation)
        latencies_ms.append((time.perf_counter() - t0) * 500.0)

        ok_pass = _is_problem_passed(prob, rep_ok)
        bad_caught = rep_bad.status == "ERROR_DETECTED"
        if ok_pass:
            canon_ok += 1
        else:
            failures.append({"id": prob.problem_id, "kind": "canonical_failed", "status": rep_ok.status, "errors": rep_ok.detected_errors})
        if bad_caught:
            trap_caught += 1
        else:
            failures.append({"id": prob.problem_id, "kind": "trap_missed", "status": rep_bad.status, "eq": prob.adversarial_trap_equation})

    return {
        "mode": "deterministic_schema_self_test_no_live_llm",
        "n_problems": len(problems),
        "canonical_passed": f"{canon_ok}/{len(problems)}",
        "adversarial_traps_caught": f"{trap_caught}/{len(problems)}",
        "median_verify_ms": round(statistics.median(latencies_ms), 3),
        "failures": failures,
    }


def run_live_benchmark(
    problems: Sequence[LiveEngineeringProblem],
    *,
    provider: str,
    model: str,
    max_retries: int = 2,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: Optional[float] = 0.0,
    max_tokens: int = 160,
) -> Dict[str, Any]:
    """Run Condition A (single-shot unverified) vs Condition B (Orthog-PhysGuard loop) on a live LLM."""
    caller = _make_provider_caller(provider, model, api_key=api_key, base_url=base_url,
                                   temperature=temperature, max_tokens=max_tokens)

    first_pass_ok = 0
    post_guard_ok = 0
    defects_caught = 0
    self_corrected = 0
    unresolved = 0
    total_retries = 0
    total_in_tok = 0
    total_out_tok = 0
    llm_ms_list: List[float] = []
    guard_ms_list: List[float] = []
    records: List[Dict[str, Any]] = []

    for prob in problems:
        var_lines = ", ".join(
            f"{sym} [{v.unit}]" + (f" = {v.value}" if v.value is not None else "")
            for sym, v in prob.variables.items()
        )
        base_prompt = f"{prob.prompt}\nDeclared variables: {var_lines}\nOutput ONLY the equation."
        prompt = base_prompt
        attempts: List[Dict[str, Any]] = []
        passed_attempt1 = False
        passed_final = False

        for attempt_idx in range(max_retries + 1):
            t_llm0 = time.perf_counter()
            raw_text, in_tok, out_tok = caller(prompt)
            llm_ms = (time.perf_counter() - t_llm0) * 1000.0
            llm_ms_list.append(llm_ms)
            total_in_tok += in_tok
            total_out_tok += out_tok

            eq = extract_equation(raw_text)
            t_g0 = time.perf_counter()
            rep = _verify_problem_equation(prob, eq)
            guard_ms = (time.perf_counter() - t_g0) * 1000.0
            guard_ms_list.append(guard_ms)

            is_ok = _is_problem_passed(prob, rep)
            attempts.append({
                "attempt": attempt_idx + 1,
                "equation": eq,
                "status": rep.status,
                "passed": is_ok,
                "errors": list(rep.detected_errors),
                "llm_ms": round(llm_ms, 2),
                "guard_ms": round(guard_ms, 3),
            })

            if attempt_idx == 0 and is_ok:
                passed_attempt1 = True
                passed_final = True
                break
            if attempt_idx > 0 and is_ok:
                passed_final = True
                break
            if attempt_idx < max_retries:
                total_retries += 1
                prompt = (
                    f"{base_prompt}\n\n"
                    f"Your previous equation `{eq}` failed deterministic verification ({rep.status}):\n"
                    f"{rep.llm_feedback}\n"
                    f"Fix the physical/mathematical error and output ONLY the corrected equation."
                )

        if passed_attempt1:
            first_pass_ok += 1
            post_guard_ok += 1
        else:
            defects_caught += 1
            if passed_final:
                post_guard_ok += 1
                self_corrected += 1
            else:
                unresolved += 1

        records.append({
            "problem_id": prob.problem_id,
            "domain": prob.domain,
            "trap_class": prob.trap_class,
            "passed_unverified_single_shot": passed_attempt1,
            "passed_with_orthog_physguard": passed_final,
            "attempts": attempts,
        })

    n = len(problems)
    return {
        "mode": "live_llm_evaluation",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provider": provider,
        "model": model,
        "orthog_physguard_version": opg.__version__,
        "n_problems": n,
        "max_retries": max_retries,
        "request_settings": {"temperature": temperature, "max_tokens": max_tokens},
        "summary": {
            "unverified_single_shot_passed": f"{first_pass_ok}/{n}",
            "unverified_single_shot_pct": round(100.0 * first_pass_ok / n, 1),
            "with_orthog_physguard_passed": f"{post_guard_ok}/{n}",
            "with_orthog_physguard_pct": round(100.0 * post_guard_ok / n, 1),
            "first_pass_defects_caught": defects_caught,
            "self_corrected_after_feedback": self_corrected,
            "flagged_unresolved": unresolved,
            "total_retry_calls": total_retries,
            "p50_llm_ms": round(statistics.median(llm_ms_list), 1) if llm_ms_list else 0.0,
            "p50_guard_ms": round(statistics.median(guard_ms_list), 3) if guard_ms_list else 0.0,
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
        },
        "records": records,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Orthog-PhysGuard 40-Problem Live Frontier LLM Benchmark")
    parser.add_argument("--self-test", action="store_true", help="Validate all 40 schemas & adversarial traps deterministically (no API key)")
    parser.add_argument("--provider", choices=("anthropic", "gemini", "openai", "openrouter", "ollama"), default=None)
    parser.add_argument("--model", default=None, help="Model ID (e.g. claude-sonnet-4-20250514, gemini-2.5-flash, gpt-4o-mini, qwen2.5:14b)")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--temperature", default="0.0",
                        help="Sampling temperature, or 'none' to omit it (required for models that reject it; anthropic only)")
    parser.add_argument("--max-tokens", type=int, default=160,
                        help="Max output tokens per call (anthropic only; raise it for models that think before answering)")
    parser.add_argument("--limit", type=int, default=40, help="Run first N problems (default 40)")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    problems = build_40_live_problems()[: max(1, min(args.limit, 40))]

    if args.self_test or args.provider is None:
        res = run_schema_self_test(problems)
        print(json.dumps(res, indent=2))
        return 0 if not res["failures"] else 1

    default_models = {
        "anthropic": "claude-sonnet-4-20250514",
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "openrouter": "anthropic/claude-sonnet-4",
        "ollama": "qwen2.5:14b",
    }
    model = args.model or default_models[args.provider]
    res = run_live_benchmark(
        problems,
        provider=args.provider,
        model=model,
        max_retries=args.max_retries,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=None if str(args.temperature).lower() == "none" else float(args.temperature),
        max_tokens=args.max_tokens,
    )
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    out_path = Path(args.out) if args.out else (ROOT / "benchmarks" / "results" / f"live_llm_{args.provider}_{safe_model}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    s = res["summary"]
    print("\n| Model | Unverified Single-Shot | + Orthog-PhysGuard (<=2 retries) | Caught & Fixed | Flagged Unresolved | Guard p50 vs LLM p50 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    print(
        f"| `{args.provider}/{model}` | {s['unverified_single_shot_passed']} ({s['unverified_single_shot_pct']}%) | "
        f"**{s['with_orthog_physguard_passed']} ({s['with_orthog_physguard_pct']}%)** | "
        f"{s['self_corrected_after_feedback']}/{s['first_pass_defects_caught']} | "
        f"{s['flagged_unresolved']} | {s['p50_guard_ms']} ms vs {s['p50_llm_ms']} ms |"
    )
    print(f"\nSaved full JSON transcript -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
