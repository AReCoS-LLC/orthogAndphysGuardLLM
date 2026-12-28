#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Harder live-LLM benchmark for Orthog-PhysGuard (pre-registered, 2026-12-27).

Twenty less-guided engineering problems in two categories:

* ``chain``      (10): one closed-form equation that composes several physical steps
                       (SI-coherent units throughout).
* ``messyUnits`` (10): inputs in the units engineers actually receive (cfm, gpm, degF,
                       psig, kPag, mA, hp, ft^2, kJ/kg, L, degC, fpm) with an SI or trade output.

Two arms per model:

* ``independent``: each problem in a fresh request.
* ``longChat``:    all 20 problems asked one after another in ONE conversation
                   (fixed seeded order), retries included in the same thread.

Condition B lets Orthog-PhysGuard reject an answer and the model retry (max 2), as in
``live_frontier_llm_benchmark.py``.

Ground truth is independent of the verifier. An answer is CORRECT when its residual
``lhs - rhs`` vanishes (relative tolerance 2e-3) on the instance values and five seeded
random value sets under EITHER convention:

* ``raw``:      every variable is the plain number in its stated unit (conversion factors
                written as literals, e.g. ``(I_ma/1000)^2*R``);
* ``quantity``: every variable is a physical quantity, evaluated in coherent SI
                (gauge pressure -> absolute, degF/degC -> K, via ``units.convert_value``).

The verifier's decision on each attempt is then compared with this ground truth to count
true catches, misses and false flags. Nothing here changes the verifier or its rules.

Usage:
    python benchmarks/harderLiveLlmBenchmark.py --self-test
    python benchmarks/harderLiveLlmBenchmark.py --model claude-sonnet-4-6 --temperature 0.0
    python benchmarks/harderLiveLlmBenchmark.py --model claude-sonnet-5-6 --temperature none
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import sympy as sp

import orthog_physguard as opg
from orthog_physguard import VariableSpec, extract_equation, verify_engineering_answer
from orthog_physguard.units import convert_value

REL_TOL = 2e-3
N_RANDOM_SETS = 5
SCORE_SEED = 20261227
CHAT_ORDER_SEED = 2026
MAX_RETRIES = 2
# Pre-registered: an answer is "flagged" only when the verifier rejects it.
ACCEPTED_STATUSES = ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

SYSTEM_MSG = (
    "You are an engineering calculation assistant. Output ONLY ONE single algebraic equation "
    "using the exact declared variable names (ASCII math: *, /, ^, +, -, ln(), exp(), sqrt(), pi). "
    "No prose, no markdown fences, no units inside the formula."
)


# --------------------------------------------------------------------------------------
# Problem definitions (FROZEN for pre-registration; do not edit after live runs)
# --------------------------------------------------------------------------------------

@dataclass
class InputVar:
    name: str
    unit: str          # unit shown to the model and given to the verifier
    siUnit: str        # coherent SI unit for the quantity convention
    lo: float
    hi: float
    instance: float


@dataclass
class HardProblem:
    problemId: str
    category: str      # chain | messyUnits
    domain: str
    prompt: str
    inputs: List[InputVar]
    outName: str
    outUnit: str
    outSiUnit: str
    canonicalSi: Callable[[Dict[str, float]], float]
    refQuantity: str
    refRaw: str
    trapEquations: List[str] = field(default_factory=list)
    fixed: Dict[str, float] = field(default_factory=dict)   # inputs held constant in random sets


def _iv(name, unit, si, lo, hi, inst):
    return InputVar(name, unit, si, lo, hi, inst)


def buildHardProblems() -> List[HardProblem]:
    P: List[HardProblem] = []
    s3 = math.sqrt(3.0)

    # ---------------------------------- chain ----------------------------------------
    P.append(HardProblem(
        "HARD-C01", "chain", "thermo_hvac",
        "A refrigeration system must deliver cooling capacity Q_evap at the evaporator. Refrigerant "
        "enters the evaporator with specific enthalpy h_evapIn and leaves it, entering the compressor, "
        "with h_compIn; it leaves the compressor with h_compOut. Write the compressor power W_comp.",
        [_iv("Q_evap", "W", "W", 5e3, 2e4, 1.0e4), _iv("h_evapIn", "J/kg", "J/kg", 2.0e5, 2.6e5, 2.5e5),
         _iv("h_compIn", "J/kg", "J/kg", 3.8e5, 4.2e5, 4.0e5), _iv("h_compOut", "J/kg", "J/kg", 4.3e5, 4.8e5, 4.4e5)],
        "W_comp", "W", "W",
        lambda v: v["Q_evap"] * (v["h_compOut"] - v["h_compIn"]) / (v["h_compIn"] - v["h_evapIn"]),
        "W_comp = Q_evap * (h_compOut - h_compIn) / (h_compIn - h_evapIn)",
        "W_comp = Q_evap * (h_compOut - h_compIn) / (h_compIn - h_evapIn)",
        ["W_comp = Q_evap * (h_compOut - h_compIn) / (h_compOut - h_evapIn)"],
    ))
    P.append(HardProblem(
        "HARD-C02", "chain", "fluid_systems",
        "Water flows at volumetric flow rate V_dot through a straight circular pipe of inner diameter "
        "D_pipe and length L_pipe. The Darcy friction factor is f_D and the water density is rho_w. "
        "Write the frictional pressure drop dp_fric.",
        [_iv("V_dot", "m^3/s", "m^3/s", 1e-3, 2e-2, 5e-3), _iv("D_pipe", "m", "m", 0.05, 0.2, 0.1),
         _iv("L_pipe", "m", "m", 10, 200, 50), _iv("f_D", "1", "1", 0.01, 0.04, 0.02),
         _iv("rho_w", "kg/m^3", "kg/m^3", 990, 1000, 998)],
        "dp_fric", "Pa", "Pa",
        lambda v: 8 * v["f_D"] * v["L_pipe"] * v["rho_w"] * v["V_dot"] ** 2 / (math.pi ** 2 * v["D_pipe"] ** 5),
        "dp_fric = 8 * f_D * L_pipe * rho_w * V_dot^2 / (pi^2 * D_pipe^5)",
        "dp_fric = 8 * f_D * L_pipe * rho_w * V_dot^2 / (pi^2 * D_pipe^5)",
        ["dp_fric = f_D * L_pipe * rho_w * V_dot^2 / (2 * D_pipe^5)",
         "dp_fric = 2 * f_D * L_pipe * rho_w * V_dot^2 / (pi^2 * D_pipe^5)"],
    ))
    P.append(HardProblem(
        "HARD-C03", "chain", "fluid_systems",
        "A supply fan moves airflow V_air against a total pressure rise dp_fan. The fan efficiency is "
        "eta_fan and the motor efficiency is eta_motor. Write the electrical input power P_elec.",
        [_iv("V_air", "m^3/s", "m^3/s", 0.5, 10, 3), _iv("dp_fan", "Pa", "Pa", 200, 1500, 600),
         _iv("eta_fan", "1", "1", 0.5, 0.85, 0.7), _iv("eta_motor", "1", "1", 0.85, 0.96, 0.92)],
        "P_elec", "W", "W",
        lambda v: v["V_air"] * v["dp_fan"] / (v["eta_fan"] * v["eta_motor"]),
        "P_elec = V_air * dp_fan / (eta_fan * eta_motor)",
        "P_elec = V_air * dp_fan / (eta_fan * eta_motor)",
        ["P_elec = V_air * dp_fan * eta_fan * eta_motor"],
    ))
    P.append(HardProblem(
        "HARD-C04", "chain", "thermo_hvac",
        "In a counterflow heat exchanger the hot stream enters at T_hotIn and leaves at T_hotOut; the "
        "cold stream enters at T_coldIn and leaves at T_coldOut. The overall heat transfer coefficient "
        "is U_hx and the area is A_hx. Write the heat duty Q_hx using the log-mean temperature difference.",
        [_iv("T_hotIn", "K", "K", 350, 370, 360), _iv("T_hotOut", "K", "K", 320, 330, 325),
         _iv("T_coldIn", "K", "K", 290, 300, 295), _iv("T_coldOut", "K", "K", 305, 315, 312),
         _iv("U_hx", "W/(m^2*K)", "W/(m^2*K)", 200, 1500, 800), _iv("A_hx", "m^2", "m^2", 1, 20, 5)],
        "Q_hx", "W", "W",
        lambda v: v["U_hx"] * v["A_hx"] * ((v["T_hotIn"] - v["T_coldOut"]) - (v["T_hotOut"] - v["T_coldIn"]))
        / math.log((v["T_hotIn"] - v["T_coldOut"]) / (v["T_hotOut"] - v["T_coldIn"])),
        "Q_hx = U_hx * A_hx * ((T_hotIn - T_coldOut) - (T_hotOut - T_coldIn)) / ln((T_hotIn - T_coldOut) / (T_hotOut - T_coldIn))",
        "Q_hx = U_hx * A_hx * ((T_hotIn - T_coldOut) - (T_hotOut - T_coldIn)) / ln((T_hotIn - T_coldOut) / (T_hotOut - T_coldIn))",
        ["Q_hx = U_hx * A_hx * ((T_hotIn - T_coldIn) - (T_hotOut - T_coldOut)) / ln((T_hotIn - T_coldIn) / (T_hotOut - T_coldOut))"],
    ))

    def _ntu(v):
        cr = v["C_hot"] / v["C_cold"]
        ntu = v["UA_hx"] / v["C_hot"]
        e = math.exp(-ntu * (1 - cr))
        return (1 - e) / (1 - cr * e) * v["C_hot"] * (v["T_hotIn"] - v["T_coldIn"])

    P.append(HardProblem(
        "HARD-C05", "chain", "thermo_hvac",
        "A counterflow heat exchanger has hot inlet temperature T_hotIn and cold inlet temperature "
        "T_coldIn. The heat capacity rates are C_hot and C_cold, with C_hot smaller than C_cold, and the "
        "overall conductance is UA_hx. Write the heat transfer rate Q_hx using the effectiveness-NTU method.",
        [_iv("T_hotIn", "K", "K", 340, 380, 360), _iv("T_coldIn", "K", "K", 280, 300, 290),
         _iv("C_hot", "W/K", "W/K", 1000, 2000, 1500), _iv("C_cold", "W/K", "W/K", 2500, 5000, 3000),
         _iv("UA_hx", "W/K", "W/K", 1000, 4000, 2500)],
        "Q_hx", "W", "W", _ntu,
        "Q_hx = (1 - exp(-UA_hx/C_hot*(1 - C_hot/C_cold))) / (1 - C_hot/C_cold*exp(-UA_hx/C_hot*(1 - C_hot/C_cold))) * C_hot * (T_hotIn - T_coldIn)",
        "Q_hx = (1 - exp(-UA_hx/C_hot*(1 - C_hot/C_cold))) / (1 - C_hot/C_cold*exp(-UA_hx/C_hot*(1 - C_hot/C_cold))) * C_hot * (T_hotIn - T_coldIn)",
        ["Q_hx = (1 - exp(-UA_hx/C_hot*(1 + C_hot/C_cold))) / (1 + C_hot/C_cold) * C_hot * (T_hotIn - T_coldIn)"],
    ))
    P.append(HardProblem(
        "HARD-C06", "chain", "mechanics_structures",
        "A simply supported timber floor joist of span L_span carries a uniform floor pressure q_floor "
        "over a tributary width b_trib. The joist has a solid rectangular section of width b_sec and depth "
        "d_sec, and elastic modulus E_mod. Write the maximum midspan deflection delta_max.",
        [_iv("q_floor", "Pa", "Pa", 1000, 5000, 2400), _iv("b_trib", "m", "m", 0.3, 0.6, 0.4),
         _iv("L_span", "m", "m", 3, 6, 4), _iv("b_sec", "m", "m", 0.04, 0.1, 0.05),
         _iv("d_sec", "m", "m", 0.15, 0.3, 0.2), _iv("E_mod", "Pa", "Pa", 8e9, 1.2e10, 1.0e10)],
        "delta_max", "m", "m",
        lambda v: 5 * v["q_floor"] * v["b_trib"] * v["L_span"] ** 4 / (32 * v["E_mod"] * v["b_sec"] * v["d_sec"] ** 3),
        "delta_max = 5 * q_floor * b_trib * L_span^4 / (32 * E_mod * b_sec * d_sec^3)",
        "delta_max = 5 * q_floor * b_trib * L_span^4 / (32 * E_mod * b_sec * d_sec^3)",
        ["delta_max = 5 * q_floor * b_trib * L_span^4 / (384 * E_mod * b_sec * d_sec^3)",
         "delta_max = 5 * q_floor * L_span^4 / (32 * E_mod * b_sec * d_sec^3)"],
    ))
    P.append(HardProblem(
        "HARD-C07", "chain", "electrical_circuits",
        "A three-phase motor delivers shaft power P_shaft at efficiency eta_mot and power factor pf_mot "
        "from a supply with line-to-line voltage V_LL. Write the line current I_line.",
        [_iv("P_shaft", "W", "W", 2e3, 5e4, 1.5e4), _iv("eta_mot", "1", "1", 0.85, 0.96, 0.92),
         _iv("pf_mot", "1", "1", 0.75, 0.92, 0.85), _iv("V_LL", "V", "V", 380, 480, 400)],
        "I_line", "A", "A",
        lambda v: v["P_shaft"] / (s3 * v["V_LL"] * v["pf_mot"] * v["eta_mot"]),
        "I_line = P_shaft / (sqrt(3) * V_LL * pf_mot * eta_mot)",
        "I_line = P_shaft / (sqrt(3) * V_LL * pf_mot * eta_mot)",
        ["I_line = P_shaft / (3 * V_LL * pf_mot * eta_mot)", "I_line = P_shaft * eta_mot / (sqrt(3) * V_LL * pf_mot)"],
    ))
    P.append(HardProblem(
        "HARD-C08", "chain", "thermo_hvac",
        "Heat flows through a wall of area A_wall made of two layers in series: thickness t_1 with "
        "thermal conductivity k_1, and thickness t_2 with conductivity k_2. The inside surface film "
        "coefficient is h_in and the outside one is h_out; the air temperatures are T_inside and "
        "T_outside. Write the heat loss Q_wall.",
        [_iv("A_wall", "m^2", "m^2", 5, 50, 20), _iv("t_1", "m", "m", 0.05, 0.2, 0.1),
         _iv("k_1", "W/(m*K)", "W/(m*K)", 0.5, 1.5, 0.8), _iv("t_2", "m", "m", 0.02, 0.15, 0.08),
         _iv("k_2", "W/(m*K)", "W/(m*K)", 0.02, 0.05, 0.035), _iv("h_in", "W/(m^2*K)", "W/(m^2*K)", 6, 10, 8),
         _iv("h_out", "W/(m^2*K)", "W/(m^2*K)", 15, 30, 25), _iv("T_inside", "K", "K", 290, 296, 293),
         _iv("T_outside", "K", "K", 250, 280, 263)],
        "Q_wall", "W", "W",
        lambda v: v["A_wall"] * (v["T_inside"] - v["T_outside"]) / (1 / v["h_in"] + v["t_1"] / v["k_1"] + v["t_2"] / v["k_2"] + 1 / v["h_out"]),
        "Q_wall = A_wall * (T_inside - T_outside) / (1/h_in + t_1/k_1 + t_2/k_2 + 1/h_out)",
        "Q_wall = A_wall * (T_inside - T_outside) / (1/h_in + t_1/k_1 + t_2/k_2 + 1/h_out)",
        ["Q_wall = A_wall * (T_inside - T_outside) / (h_in + k_1/t_1 + k_2/t_2 + h_out)"],
    ))
    P.append(HardProblem(
        "HARD-C09", "chain", "fluid_systems",
        "A pump moves water at volumetric flow V_dot from a suction absolute pressure p_suc to a "
        "discharge absolute pressure p_dis, and the discharge point is a height dz above the suction "
        "point. Water density is rho_w and gravitational acceleration is g_acc. The pump efficiency is "
        "eta_pump and the motor efficiency is eta_motor; neglect velocity change and pipe losses between "
        "the two points. Write the electrical input power P_elec.",
        [_iv("V_dot", "m^3/s", "m^3/s", 2e-3, 3e-2, 1e-2), _iv("p_suc", "Pa", "Pa", 1.0e5, 2.0e5, 1.5e5),
         _iv("p_dis", "Pa", "Pa", 3.0e5, 6.0e5, 4.0e5), _iv("dz", "m", "m", 0, 20, 5),
         _iv("rho_w", "kg/m^3", "kg/m^3", 990, 1000, 998), _iv("g_acc", "m/s^2", "m/s^2", 9.80665, 9.80665, 9.80665),
         _iv("eta_pump", "1", "1", 0.55, 0.85, 0.7), _iv("eta_motor", "1", "1", 0.85, 0.95, 0.9)],
        "P_elec", "W", "W",
        lambda v: v["V_dot"] * ((v["p_dis"] - v["p_suc"]) + v["rho_w"] * v["g_acc"] * v["dz"]) / (v["eta_pump"] * v["eta_motor"]),
        "P_elec = V_dot * ((p_dis - p_suc) + rho_w * g_acc * dz) / (eta_pump * eta_motor)",
        "P_elec = V_dot * ((p_dis - p_suc) + rho_w * g_acc * dz) / (eta_pump * eta_motor)",
        ["P_elec = V_dot * (p_dis - p_suc) / (eta_pump * eta_motor)",
         "P_elec = V_dot * ((p_dis - p_suc) - rho_w * g_acc * dz) / (eta_pump * eta_motor)"],
    ))
    P.append(HardProblem(
        "HARD-C10", "chain", "electrical_circuits",
        "A capacitor of capacitance C_cap, initially uncharged, charges through a series resistor R_ser "
        "from a DC source of voltage V_src for a time t_chg. Write the energy E_cap stored in the "
        "capacitor at the end of that time.",
        [_iv("C_cap", "farad", "farad", 1e-4, 1e-2, 1e-3), _iv("R_ser", "Ohm", "Ohm", 100, 5000, 1000),
         _iv("V_src", "V", "V", 5, 48, 24), _iv("t_chg", "s", "s", 0.1, 5, 1)],
        "E_cap", "J", "J",
        lambda v: 0.5 * v["C_cap"] * v["V_src"] ** 2 * (1 - math.exp(-v["t_chg"] / (v["R_ser"] * v["C_cap"]))) ** 2,
        "E_cap = 0.5 * C_cap * V_src^2 * (1 - exp(-t_chg / (R_ser * C_cap)))^2",
        "E_cap = 0.5 * C_cap * V_src^2 * (1 - exp(-t_chg / (R_ser * C_cap)))^2",
        ["E_cap = 0.5 * C_cap * V_src^2 * (1 - exp(-t_chg / (R_ser * C_cap)))",
         "E_cap = C_cap * V_src^2 * (1 - exp(-t_chg / (R_ser * C_cap)))^2"],
    ))

    # ------------------------------- messy units -------------------------------------
    CFM = 0.00047194744320000004
    GPM = 6.30901964e-05
    P.append(HardProblem(
        "HARD-M01", "messyUnits", "thermo_hvac",
        "An air handler supplies V_air of air with density rho_air and specific heat cp_air. Air returns "
        "at T_return and is supplied at T_supply. Write the sensible cooling rate Q_sens.",
        [_iv("V_air", "cfm", "m^3/s", 500, 5000, 2000), _iv("rho_air", "kg/m^3", "kg/m^3", 1.15, 1.25, 1.2),
         _iv("cp_air", "J/(kg*K)", "J/(kg*K)", 1005, 1007, 1006), _iv("T_return", "degF", "K", 72, 80, 75),
         _iv("T_supply", "degF", "K", 52, 58, 55)],
        "Q_sens", "W", "W",
        lambda v: v["V_air"] * v["rho_air"] * v["cp_air"] * (v["T_return"] - v["T_supply"]),
        "Q_sens = V_air * rho_air * cp_air * (T_return - T_supply)",
        f"Q_sens = V_air * {CFM} * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
        ["Q_sens = V_air * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
         f"Q_sens = V_air * {CFM} * rho_air * cp_air * (T_return - T_supply)"],
    ))
    P.append(HardProblem(
        "HARD-M02", "messyUnits", "thermo_hvac",
        "A chilled-water coil has water flow V_chw with density rho_w and specific heat cp_w. Water enters "
        "the coil at T_chwIn and leaves at T_chwOut. Write the coil load Q_coil.",
        [_iv("V_chw", "gpm", "m^3/s", 20, 400, 100), _iv("rho_w", "kg/m^3", "kg/m^3", 998, 1000, 999),
         _iv("cp_w", "J/(kg*K)", "J/(kg*K)", 4180, 4200, 4190), _iv("T_chwIn", "degF", "K", 42, 46, 44),
         _iv("T_chwOut", "degF", "K", 52, 58, 56)],
        "Q_coil", "kW", "W",
        lambda v: v["V_chw"] * v["rho_w"] * v["cp_w"] * (v["T_chwOut"] - v["T_chwIn"]),
        "Q_coil = V_chw * rho_w * cp_w * (T_chwOut - T_chwIn)",
        f"Q_coil = V_chw * {GPM} * rho_w * cp_w * (T_chwOut - T_chwIn) * 5 / 9 / 1000",
        [f"Q_coil = V_chw * {GPM} * rho_w * cp_w * (T_chwOut - T_chwIn) * 5 / 9",
         f"Q_coil = V_chw * {GPM} * rho_w * cp_w * (T_chwOut - T_chwIn) / 1000"],
    ))
    P.append(HardProblem(
        "HARD-M03", "messyUnits", "thermo_hvac",
        "Refrigerant flows through an evaporator at mass flow m_ref, entering with specific enthalpy "
        "h_evIn and leaving with h_evOut. Write the refrigeration capacity Q_tons.",
        [_iv("m_ref", "kg/s", "kg/s", 0.05, 0.5, 0.2), _iv("h_evIn", "kJ/kg", "J/kg", 200, 260, 250),
         _iv("h_evOut", "kJ/kg", "J/kg", 380, 420, 400)],
        "Q_tons", "ton_ref", "W",
        lambda v: v["m_ref"] * (v["h_evOut"] - v["h_evIn"]),
        "Q_tons = m_ref * (h_evOut - h_evIn)",
        "Q_tons = m_ref * (h_evOut - h_evIn) / 3.5168528420667",
        ["Q_tons = m_ref * (h_evOut - h_evIn) / 12000", "Q_tons = m_ref * (h_evOut - h_evIn) * 1000 / 12000"],
    ))
    P.append(HardProblem(
        "HARD-M04", "messyUnits", "thermo_hvac",
        "On a refrigeration system the suction gauge reads p_sucGauge and the discharge gauge reads "
        "p_disGauge. Local atmospheric pressure is p_atm. Write the compression ratio CR_comp.",
        [_iv("p_sucGauge", "psig", "Pa", 30, 80, 60), _iv("p_disGauge", "psig", "Pa", 150, 300, 250),
         _iv("p_atm", "psia", "Pa", 14.695948775513, 14.695948775513, 14.695948775513)],
        "CR_comp", "1", "1",
        lambda v: v["p_disGauge"] / v["p_sucGauge"],   # quantity convention: gauge already made absolute
        "CR_comp = p_disGauge / p_sucGauge",
        "CR_comp = (p_disGauge + p_atm) / (p_sucGauge + p_atm)",
        ["CR_comp = (p_disGauge + p_atm) / p_sucGauge"],
    ))
    P.append(HardProblem(
        "HARD-M05", "messyUnits", "fluid_systems",
        "A rigid tank of volume V_tank holds air with specific gas constant R_air. The tank gauge reads "
        "p_tankGauge, local atmospheric pressure is p_atm, and the air temperature is T_tank. Write the "
        "mass of air m_air in the tank.",
        [_iv("V_tank", "L", "m^3", 50, 500, 200), _iv("R_air", "J/(kg*K)", "J/(kg*K)", 287.05, 287.05, 287.05),
         _iv("p_tankGauge", "kPag", "Pa", 200, 800, 500), _iv("p_atm", "kPaa", "Pa", 101.325, 101.325, 101.325),
         _iv("T_tank", "degC", "K", 10, 40, 25)],
        "m_air", "kg", "kg",
        lambda v: v["p_tankGauge"] * v["V_tank"] / (v["R_air"] * v["T_tank"]),
        "m_air = p_tankGauge * V_tank / (R_air * T_tank)",
        "m_air = (p_tankGauge + p_atm) * V_tank / (R_air * (T_tank + 273.15))",
        ["m_air = p_tankGauge * V_tank / (R_air * (T_tank + 273.15))",
         "m_air = (p_tankGauge + p_atm) * 1000 * V_tank / (R_air * (T_tank + 273.15))"],
    ))
    P.append(HardProblem(
        "HARD-M06", "messyUnits", "electrical_circuits",
        "A pressure transmitter outputs a 4-20 mA loop current I_loop over its calibrated range from "
        "p_rangeLo to p_rangeHi. Write the measured pressure p_meas.",
        [_iv("I_loop", "mA", "A", 4, 20, 12), _iv("p_rangeLo", "kPa", "Pa", 0, 100, 0),
         _iv("p_rangeHi", "kPa", "Pa", 500, 2000, 1000)],
        "p_meas", "kPa", "Pa",
        lambda v: v["p_rangeLo"] + (v["p_rangeHi"] - v["p_rangeLo"]) * (v["I_loop"] - 0.004) / 0.016,
        "p_meas = p_rangeLo + (p_rangeHi - p_rangeLo) * (I_loop - 0.004) / 0.016",
        "p_meas = p_rangeLo + (p_rangeHi - p_rangeLo) * (I_loop - 4) / 16",
        ["p_meas = p_rangeLo + (p_rangeHi - p_rangeLo) * I_loop / 20",
         "p_meas = (p_rangeHi - p_rangeLo) * (I_loop - 4) / 16"],
    ))
    P.append(HardProblem(
        "HARD-M07", "messyUnits", "electrical_circuits",
        "A current I_sense flows through a shunt resistor R_shunt. Write the power P_shunt dissipated in the shunt.",
        [_iv("I_sense", "mA", "A", 5, 500, 150), _iv("R_shunt", "Ohm", "Ohm", 0.01, 10, 2)],
        "P_shunt", "W", "W",
        lambda v: v["I_sense"] ** 2 * v["R_shunt"],
        "P_shunt = I_sense^2 * R_shunt",
        "P_shunt = (I_sense / 1000)^2 * R_shunt",
        ["P_shunt = I_sense^2 * R_shunt / 1000"],
    ))
    P.append(HardProblem(
        "HARD-M08", "messyUnits", "fluid_systems",
        "Air with density rho_air flows in a duct at velocity v_duct. Write the velocity pressure p_vel.",
        [_iv("v_duct", "fpm", "m/s", 400, 2500, 1200), _iv("rho_air", "kg/m^3", "kg/m^3", 1.15, 1.25, 1.2)],
        "p_vel", "Pa", "Pa",
        lambda v: 0.5 * v["rho_air"] * v["v_duct"] ** 2,
        "p_vel = 0.5 * rho_air * v_duct^2",
        "p_vel = 0.5 * rho_air * (v_duct * 0.00508)^2",
        ["p_vel = 0.5 * rho_air * v_duct^2 * 0.00508", "p_vel = rho_air * (v_duct * 0.00508)^2"],
    ))
    P.append(HardProblem(
        "HARD-M09", "messyUnits", "electrical_circuits",
        "A three-phase motor rated P_motor delivers that shaft output at efficiency eta_mot and power "
        "factor pf_mot on a supply with line-to-line voltage V_LL. Write the line current I_line.",
        [_iv("P_motor", "hp", "W", 2, 60, 20), _iv("eta_mot", "1", "1", 0.85, 0.96, 0.92),
         _iv("pf_mot", "1", "1", 0.75, 0.92, 0.85), _iv("V_LL", "V", "V", 208, 480, 460)],
        "I_line", "A", "A",
        lambda v: v["P_motor"] / (s3 * v["V_LL"] * v["pf_mot"] * v["eta_mot"]),
        "I_line = P_motor / (sqrt(3) * V_LL * pf_mot * eta_mot)",
        "I_line = P_motor * 745.69987158227 / (sqrt(3) * V_LL * pf_mot * eta_mot)",
        ["I_line = P_motor * 745.7 / (3 * V_LL * pf_mot * eta_mot)", "I_line = P_motor * 746 / (V_LL * pf_mot * eta_mot)"],
    ))
    P.append(HardProblem(
        "HARD-M10", "messyUnits", "thermo_hvac",
        "A window of area A_win has U-factor U_win. The indoor air temperature is T_in and the outdoor "
        "air temperature is T_out. Write the conduction heat loss Q_win through the window.",
        [_iv("A_win", "ft^2", "m^2", 10, 200, 40), _iv("U_win", "W/(m^2*K)", "W/(m^2*K)", 1.0, 5.0, 2.5),
         _iv("T_in", "degF", "K", 68, 74, 70), _iv("T_out", "degF", "K", -10, 40, 20)],
        "Q_win", "W", "W",
        lambda v: v["U_win"] * v["A_win"] * (v["T_in"] - v["T_out"]),
        "Q_win = U_win * A_win * (T_in - T_out)",
        "Q_win = U_win * A_win * 0.09290304 * (T_in - T_out) * 5 / 9",
        ["Q_win = U_win * A_win * (T_in - T_out) * 5 / 9", "Q_win = U_win * A_win * 0.09290304 * (T_in - T_out)"],
    ))
    assert len(P) == 20
    return P


# --------------------------------------------------------------------------------------
# Independent ground-truth scorer (does not call the verifier)
# --------------------------------------------------------------------------------------

def _toSi(value: float, unit: str, siUnit: str) -> float:
    if unit == siUnit:
        return float(value)
    return float(convert_value(value, unit, siUnit))


def _fromSi(valueSi: float, unit: str, siUnit: str) -> float:
    if unit == siUnit:
        return float(valueSi)
    return float(convert_value(valueSi, siUnit, unit))


def valueSets(prob: HardProblem, n: int = N_RANDOM_SETS, seed: int = SCORE_SEED) -> List[Dict[str, Tuple[float, float]]]:
    """Instance set plus n seeded random sets: {name: (rawValue, siValue)} incl. the output."""
    rng = random.Random(f"{seed}:{prob.problemId}")
    sets = []
    for k in range(n + 1):
        raw = {}
        for iv in prob.inputs:
            raw[iv.name] = iv.instance if k == 0 else rng.uniform(iv.lo, iv.hi)
        si = {iv.name: _toSi(raw[iv.name], iv.unit, iv.siUnit) for iv in prob.inputs}
        outSi = prob.canonicalSi(si)
        outRaw = _fromSi(outSi, prob.outUnit, prob.outSiUnit)
        row = {iv.name: (raw[iv.name], si[iv.name]) for iv in prob.inputs}
        row[prob.outName] = (outRaw, outSi)
        sets.append(row)
    return sets


_FUNCS = {"ln": sp.log, "log": sp.log, "exp": sp.exp, "sqrt": sp.sqrt, "pi": sp.pi, "e": sp.E}


def _parseEquation(eq: str, names: Sequence[str]) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    s = eq.strip().strip("$").replace("\\cdot", "*").replace("×", "*").replace("·", "*").replace("−", "-")
    s = s.replace("^", "**")
    if s.count("=") != 1:
        return None
    lhs, rhs = s.split("=")
    loc = dict(_FUNCS)
    loc.update({n: sp.Symbol(n) for n in names})
    try:
        l = sp.sympify(lhs, locals=loc)
        r = sp.sympify(rhs, locals=loc)
    except Exception:
        return None
    if not isinstance(l, sp.Expr) or not isinstance(r, sp.Expr):
        return None
    return l, r


def scoreAnswer(prob: HardProblem, eq: str) -> Dict[str, Any]:
    names = [iv.name for iv in prob.inputs] + [prob.outName]
    parsed = _parseEquation(eq, names)
    if parsed is None:
        return {"verdict": "unparseable", "raw": False, "quantity": False}
    l, r = parsed
    free = {str(x) for x in (l.free_symbols | r.free_symbols)}
    if prob.outName not in free:
        return {"verdict": "noOutputVariable", "raw": False, "quantity": False}
    if not free.issubset(set(names)):
        return {"verdict": "undeclaredSymbols", "raw": False, "quantity": False, "extra": sorted(free - set(names))}
    res = sp.lambdify([sp.Symbol(n) for n in names], l - r, modules=["math"])
    scaleF = sp.lambdify([sp.Symbol(n) for n in names], sp.Abs(l) + sp.Abs(r), modules=["math"])
    ok = {"raw": True, "quantity": True}
    for row in valueSets(prob):
        for conv, idx in (("raw", 0), ("quantity", 1)):
            if not ok[conv]:
                continue
            args = [row[n][idx] for n in names]
            try:
                d = abs(complex(res(*args)))
                sc = abs(complex(scaleF(*args))) / 2.0
                if not (math.isfinite(d) and math.isfinite(sc)) or d > REL_TOL * max(sc, 1e-300):
                    ok[conv] = False
            except Exception:
                ok[conv] = False
    verdict = "correct" if (ok["raw"] or ok["quantity"]) else "wrong"
    return {"verdict": verdict, "raw": ok["raw"], "quantity": ok["quantity"]}


# --------------------------------------------------------------------------------------
# Verifier call (unchanged library; values are the instance set)
# --------------------------------------------------------------------------------------

def verifierVariables(prob: HardProblem) -> Dict[str, VariableSpec]:
    row = valueSets(prob, n=0)[0]
    vs = {iv.name: VariableSpec(iv.unit, iv.instance) for iv in prob.inputs}
    vs[prob.outName] = VariableSpec(prob.outUnit, row[prob.outName][0])
    return vs


def runVerifier(prob: HardProblem, eq: str) -> Any:
    return verify_engineering_answer(eq, verifierVariables(prob), domain=prob.domain)


def problemPrompt(prob: HardProblem) -> str:
    lines = [prob.prompt, "Given (use these exact names; values are in the units shown):"]
    for iv in prob.inputs:
        lines.append(f"  {iv.name} [{iv.unit}] = {iv.instance:g}")
    lines.append(f"Unknown: {prob.outName} [{prob.outUnit}]")
    lines.append(f"Write one equation for {prob.outName} in terms of the given variable names.")
    return "\n".join(lines)


def problemSetSha256() -> str:
    src = Path(__file__).read_text(encoding="utf-8")
    start = src.index("# Problem definitions (FROZEN")
    end = src.index("# Independent ground-truth scorer")
    return hashlib.sha256(src[start:end].encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Self-test (no API key)
# --------------------------------------------------------------------------------------

def runSelfTest() -> Dict[str, Any]:
    out = []
    failures = []
    for p in buildHardProblems():
        sq = scoreAnswer(p, p.refQuantity)
        sr = scoreAnswer(p, p.refRaw)
        traps = [scoreAnswer(p, t)["verdict"] for t in p.trapEquations]
        vq = runVerifier(p, p.refQuantity)
        vr = runVerifier(p, p.refRaw)
        vt = [runVerifier(p, t).status for t in p.trapEquations]
        if not sq["quantity"]:
            failures.append(f"{p.problemId}: refQuantity not correct under quantity convention")
        if not sr["raw"]:
            failures.append(f"{p.problemId}: refRaw not correct under raw convention")
        if any(t != "wrong" for t in traps):
            failures.append(f"{p.problemId}: a trap equation is not scored wrong ({traps})")
        out.append({
            "problemId": p.problemId, "category": p.category,
            "verifierOnRefQuantity": vq.status, "verifierOnRefRaw": vr.status,
            "verifierOnTraps": vt,
        })
    return {"mode": "harderSelfTestNoLiveLlm", "problemSetSha256": problemSetSha256(),
            "problems": out, "failures": failures}


# --------------------------------------------------------------------------------------
# Live runs (Anthropic Messages API, stdlib HTTP)
# --------------------------------------------------------------------------------------

def makeAnthropicCaller(model: str, temperature: Optional[float], maxTokens: int, timeoutS: float = 120.0):
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise ValueError("Set ANTHROPIC_API_KEY for live runs.")

    def call(messages: List[Dict[str, str]]) -> Tuple[str, int, int, str]:
        body: Dict[str, Any] = {"model": model, "max_tokens": maxTokens, "system": SYSTEM_MSG, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
            method="POST")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeoutS) as resp:
                    b = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                # Transient overload/rate limit only; any other HTTP error stops the run.
                if e.code in (429, 529, 500, 503) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        text = "".join(str(c.get("text", "")) for c in b.get("content", []) if c.get("type") == "text")
        u = b.get("usage", {})
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)), str(b.get("stop_reason"))

    return call


def _attempt(prob, raw, inTok, outTok, stop, llmMs) -> Dict[str, Any]:
    eq = extract_equation(raw)
    t0 = time.perf_counter()
    rep = runVerifier(prob, eq)
    gMs = (time.perf_counter() - t0) * 1000.0
    truth = scoreAnswer(prob, eq)
    return {"rawText": raw, "equation": eq, "stopReason": stop, "verifierStatus": rep.status,
            "verifierPassed": rep.status in ACCEPTED_STATUSES, "verifierErrors": list(rep.detected_errors),
            "truth": truth["verdict"], "truthRaw": truth["raw"], "truthQuantity": truth["quantity"],
            "inputTokens": inTok, "outputTokens": outTok, "llmMs": round(llmMs, 1), "guardMs": round(gMs, 3),
            "_feedback": rep.llm_feedback}


def _feedbackMsg(eq: str, a: Dict[str, Any]) -> str:
    return (f"Your previous equation `{eq}` failed deterministic verification ({a['verifierStatus']}):\n"
            f"{a['_feedback']}\nFix the error and output ONLY the corrected equation.")


def runArm(call, problems: Sequence[HardProblem], arm: str) -> List[Dict[str, Any]]:
    records = []
    history: List[Dict[str, str]] = []
    for prob in problems:
        msgs = list(history) if arm == "longChat" else []
        msgs.append({"role": "user", "content": problemPrompt(prob)})
        attempts = []
        for k in range(MAX_RETRIES + 1):
            t0 = time.perf_counter()
            raw, it, ot, stop = call(msgs)
            a = _attempt(prob, raw, it, ot, stop, (time.perf_counter() - t0) * 1000.0)
            a["attempt"] = k + 1
            a["chatDepthMessages"] = len(msgs)
            attempts.append(a)
            msgs.append({"role": "assistant", "content": raw if raw.strip() else "(no answer)"})
            if a["verifierPassed"] or k == MAX_RETRIES:
                break
            msgs.append({"role": "user", "content": _feedbackMsg(a["equation"], a)})
        if arm == "longChat":
            history = msgs
        for a in attempts:
            a.pop("_feedback", None)
        records.append({"problemId": prob.problemId, "category": prob.category, "attempts": attempts})
        print(f"  {arm} {prob.problemId}: " + " -> ".join(f"{a['truth']}/{a['verifierStatus']}" for a in attempts), flush=True)
    return records


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    s = {"n": len(records), "firstCorrect": 0, "firstWrong": 0, "firstUnusable": 0,
         "truePositiveCaught": 0, "falseNegativeMissed": 0, "falsePositiveFlagged": 0, "trueNegativePassed": 0,
         "finalCorrect": 0, "finalWrongButPassed": 0, "finalFlaggedUnresolved": 0,
         "wrongCorrectedAfterFeedback": 0, "correctBrokenAfterFalseFlag": 0, "retryCalls": 0,
         "firstCorrectRawConvention": 0, "firstCorrectQuantityConvention": 0}
    for r in records:
        a0, af = r["attempts"][0], r["attempts"][-1]
        s["retryCalls"] += len(r["attempts"]) - 1
        good0 = a0["truth"] == "correct"
        if good0:
            s["firstCorrect"] += 1
            s["firstCorrectRawConvention"] += int(a0["truthRaw"])
            s["firstCorrectQuantityConvention"] += int(a0["truthQuantity"])
        elif a0["truth"] == "wrong":
            s["firstWrong"] += 1
        else:
            s["firstUnusable"] += 1
        flagged = not a0["verifierPassed"]
        if not good0 and flagged:
            s["truePositiveCaught"] += 1
        elif not good0 and not flagged:
            s["falseNegativeMissed"] += 1
        elif good0 and flagged:
            s["falsePositiveFlagged"] += 1
        else:
            s["trueNegativePassed"] += 1
        goodF = af["truth"] == "correct"
        s["finalCorrect"] += int(goodF)
        if not goodF and af["verifierPassed"]:
            s["finalWrongButPassed"] += 1
        if not af["verifierPassed"]:
            s["finalFlaggedUnresolved"] += 1
        if not good0 and goodF:
            s["wrongCorrectedAfterFeedback"] += 1
        if good0 and not goodF:
            s["correctBrokenAfterFalseFlag"] += 1
    return s


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harder pre-registered live-LLM benchmark for Orthog-PhysGuard")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--temperature", default="0.0", help="float, or 'none' to omit (models that reject it)")
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--arms", default="independent,longChat")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.self_test or not args.model:
        res = runSelfTest()
        print(json.dumps(res, indent=2))
        return 0 if not res["failures"] else 1

    temp = None if str(args.temperature).lower() == "none" else float(args.temperature)
    probs = buildHardProblems()
    call = makeAnthropicCaller(args.model, temp, args.max_tokens)
    result: Dict[str, Any] = {
        "mode": "harderLiveLlmEvaluation", "preRegistration": "benchmarks/harderLiveLlmPreRegistration.md",
        "problemSetSha256": problemSetSha256(), "provider": "anthropic", "model": args.model,
        "requestSettings": {"temperature": temp, "maxTokens": args.max_tokens, "maxRetries": MAX_RETRIES},
        "scoring": {"relTol": REL_TOL, "randomSets": N_RANDOM_SETS, "seed": SCORE_SEED, "conventions": ["raw", "quantity"]},
        "orthogPhysguardVersion": opg.__version__,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "arms": {},
    }
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        order = list(probs)
        if arm == "longChat":
            random.Random(CHAT_ORDER_SEED).shuffle(order)
        recs = runArm(call, order, arm)
        allAtt = [a for r in recs for a in r["attempts"]]
        result["arms"][arm] = {
            "summary": summarize(recs),
            "byCategory": {c: summarize([r for r in recs if r["category"] == c]) for c in ("chain", "messyUnits")},
            "tokens": {"input": sum(a["inputTokens"] for a in allAtt), "output": sum(a["outputTokens"] for a in allAtt)},
            "p50LlmMs": statistics.median(a["llmMs"] for a in allAtt),
            "p50GuardMs": statistics.median(a["guardMs"] for a in allAtt),
            "records": recs,
        }
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    outPath = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / f"harderLive_anthropic_{safe}.json"
    outPath.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for arm, d in result["arms"].items():
        print(arm, json.dumps(d["summary"]), "tokens", d["tokens"])
    print("saved", outPath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
