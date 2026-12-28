#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Long-chat stress pilot benchmark for Orthog-PhysGuard (pre-registered, 2026-12-28).

64 dependent calculation steps in ONE continuous conversation on a single realistic
central building HVAC plant design project:
  Phase 1 (01-10): Zone thermal loads & ventilation (IP: ft^2, BTU/h, dF, RT)
  Phase 2 (11-18): Air-handler units, ducts & fans (IP <-> SI: cfm, fpm, inH2O, Pa, m^3/s, kW, hp)
  Phase 3 (19-26): Chilled-water loop, friction & pumps (gpm, ft, psig/psia, kW, hp)
  Phase 4 (27-34): Centrifugal chiller & Carnot cycle (kW, RT, degC -> K, kPag/kPa, kJ/kg)
  Phase 5 (35-42): Condenser water & cooling tower (gpm, degF -> degC, kg/s, kW)
  Phase 6 (43-48): Electrical feeders, 3-phase power, BMS 4-20 mA & plant KPI (long-range recall)
  Phase 7 (49-56): Design Revision #1 (Q_labEquip_btuh 180k -> 300k, dT_chw_F 12 -> 10 dF)
  Phase 8 (57-64): Design Revision #2 (p_atm 14.3 -> 13.8 psia, COP 5.2 -> 5.8) & annual energy/CO2

Two arms per model:
  - verifierOff: 64-step continuous chat with no verifier intervention (raw model error rate).
  - verifierOn:  64-step continuous chat with Orthog-PhysGuard checking every step (<= 2 retries).

Independent ground truth (ZERO imports from orthog_physguard in scorer or unit table):
  Every step requires BOTH an algebraic equation (`EQUATION: <out> = <expr>`) and its active
  numeric evaluation (`VALUE: <number>`). An answer is CORRECT iff:
    1) Its algebraic equation residual vanishes (rel_tol = 2e-3) on the active instance AND
       5 seeded random value sets under the numeric_value (raw) convention requested by the prompt; AND
    2) Its numeric VALUE matches the active reference chain within rel_tol = 2e-3 (stale values
       from pre-Revision-1 OR Rev-1-only/missed-Rev-2 inputs are explicitly tagged `staleInputUsed=True`).

No errors are planted in any prompt. Every prompt is an honest engineering task.

Usage:
    python benchmarks/longChatStressBenchmark.py --self-test
    python benchmarks/longChatStressBenchmark.py --estimate-cost
    python benchmarks/longChatStressBenchmark.py --model claude-sonnet-4-6 --temperature 0.0
    python benchmarks/longChatStressBenchmark.py --model claude-sonnet-5-6 --temperature none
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
from orthog_physguard import VariableSpec, verify_engineering_answer

REL_TOL = 2e-3
STALE_MATCH_TOL = 1e-2
N_RANDOM_SETS = 5
SCORE_SEED = 20261228
MAX_RETRIES = 2
ACCEPTED_STATUSES = ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

# Official Anthropic list prices (USD per 1M tokens) used only for pre-run cost estimates
MODEL_PRICING_USD_PER_M: Dict[str, Tuple[float, float]] = {
    "claude-haiku-5-5":  (0.25, 1.25),
    "claude-sonnet-5-6": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}

SYSTEM_MSG = (
    "You are an HVAC central-plant engineering assistant working through one continuous design "
    "calculation chain. Later steps reuse earlier project variables by exact name, and design "
    "revisions supersede earlier values for all subsequent steps. "
    "For every step, output EXACTLY two lines and nothing else:\n"
    "EQUATION: <outputVar> = <single ASCII algebraic expression using declared variable names "
    "with explicit numeric unit conversion factors so plain numbers in their stated units evaluate "
    "to the output unit; operators *, /, ^, +, -, sqrt(), ln(), exp(), pi>\n"
    "VALUE: <plain decimal number in the requested output unit, at least 5 significant figures, no unit text>"
)


# --------------------------------------------------------------------------------------
# Problem definitions (FROZEN for pre-registration; do not edit after live runs)
# --------------------------------------------------------------------------------------

@dataclass
class StressStep:
    stepId: str
    phase: str
    domain: str
    prompt: str
    inputNames: List[str]
    newConstants: Dict[str, Tuple[str, str, float, float, float]]  # name -> (unit, siUnit, value, lo, hi)
    revisions: Dict[str, float]                                     # name -> revised value taking effect here
    outName: str
    outUnit: str
    outSiUnit: str
    canonicalSi: Callable[[Dict[str, float]], float]
    refRaw: str
    wrongSamples: List[str] = field(default_factory=list)
    revisionEpoch: int = 0
    postRevision: bool = False


def buildLongChatSteps() -> List[StressStep]:
    """Build the 64-step continuous central HVAC plant design chain (FROZEN)."""
    S: List[StressStep] = []
    G_SI = 9.80665

    # ----------------------------------------------------------------------------------
    # PHASE 1 (Steps 01-10): Zone Thermal Loads & Ventilation (IP: ft^2, BTU/h, dF, RT)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-01", "phase1_zones", "thermo_hvac",
        "Project kickoff — Central Chilled-Water Plant for a 4-zone research building. "
        "Step 1: Compute North Office zone sensible cooling load Q_northSens_btuh [BTU/h] from "
        "floor area A_north_ft2 [ft^2] and sensible load intensity q_northSens_btuhft2 [BTU/(h*ft^2)].",
        ["A_north_ft2", "q_northSens_btuhft2"],
        {
            "A_north_ft2": ("ft^2", "m^2", 24000.0, 15000.0, 35000.0),
            "q_northSens_btuhft2": ("BTU/(h*ft^2)", "W/m^2", 22.0, 15.0, 35.0),
        },
        {}, "Q_northSens_btuh", "BTU/h", "W",
        lambda v: v["A_north_ft2"] * v["q_northSens_btuhft2"],
        "Q_northSens_btuh = A_north_ft2 * q_northSens_btuhft2",
        ["Q_northSens_btuh = A_north_ft2 / q_northSens_btuhft2"],
    ))
    S.append(StressStep(
        "LCS-02", "phase1_zones", "thermo_hvac",
        "Step 2: Compute South Perimeter sensible cooling load Q_southSens_btuh [BTU/h] as the sum "
        "of internal sensible load (A_south_ft2 * q_southInt_btuhft2) plus solar glazing gain Q_southSolar_btuh [BTU/h].",
        ["A_south_ft2", "q_southInt_btuhft2", "Q_southSolar_btuh"],
        {
            "A_south_ft2": ("ft^2", "m^2", 20000.0, 12000.0, 30000.0),
            "q_southInt_btuhft2": ("BTU/(h*ft^2)", "W/m^2", 26.0, 18.0, 40.0),
            "Q_southSolar_btuh": ("BTU/h", "W", 190000.0, 100000.0, 320000.0),
        },
        {}, "Q_southSens_btuh", "BTU/h", "W",
        lambda v: v["A_south_ft2"] * v["q_southInt_btuhft2"] + v["Q_southSolar_btuh"],
        "Q_southSens_btuh = A_south_ft2 * q_southInt_btuhft2 + Q_southSolar_btuh",
        ["Q_southSens_btuh = A_south_ft2 * q_southInt_btuhft2 - Q_southSolar_btuh"],
    ))
    S.append(StressStep(
        "LCS-03", "phase1_zones", "thermo_hvac",
        "Step 3: Compute Core Labs sensible cooling load Q_labSens_btuh [BTU/h] as base envelope/lighting "
        "load (A_lab_ft2 * q_labBase_btuhft2) plus laboratory equipment heat gain Q_labEquip_btuh [BTU/h].",
        ["A_lab_ft2", "q_labBase_btuhft2", "Q_labEquip_btuh"],
        {
            "A_lab_ft2": ("ft^2", "m^2", 14000.0, 8000.0, 22000.0),
            "q_labBase_btuhft2": ("BTU/(h*ft^2)", "W/m^2", 30.0, 20.0, 45.0),
            "Q_labEquip_btuh": ("BTU/h", "W", 180000.0, 100000.0, 400000.0),
        },
        {}, "Q_labSens_btuh", "BTU/h", "W",
        lambda v: v["A_lab_ft2"] * v["q_labBase_btuhft2"] + v["Q_labEquip_btuh"],
        "Q_labSens_btuh = A_lab_ft2 * q_labBase_btuhft2 + Q_labEquip_btuh",
        ["Q_labSens_btuh = A_lab_ft2 * q_labBase_btuhft2"],
    ))
    S.append(StressStep(
        "LCS-04", "phase1_zones", "thermo_hvac",
        "Step 4: Compute Atrium & Conference sensible cooling load Q_atriumSens_btuh [BTU/h] from "
        "area A_atrium_ft2 [ft^2] and intensity q_atriumSens_btuhft2 [BTU/(h*ft^2)].",
        ["A_atrium_ft2", "q_atriumSens_btuhft2"],
        {
            "A_atrium_ft2": ("ft^2", "m^2", 10000.0, 6000.0, 18000.0),
            "q_atriumSens_btuhft2": ("BTU/(h*ft^2)", "W/m^2", 32.0, 20.0, 45.0),
        },
        {}, "Q_atriumSens_btuh", "BTU/h", "W",
        lambda v: v["A_atrium_ft2"] * v["q_atriumSens_btuhft2"],
        "Q_atriumSens_btuh = A_atrium_ft2 * q_atriumSens_btuhft2",
        ["Q_atriumSens_btuh = A_atrium_ft2 * q_atriumSens_btuhft2 / 12"],
    ))
    S.append(StressStep(
        "LCS-05", "phase1_zones", "thermo_hvac",
        "Step 5: Compute total space sensible cooling load Q_spaceSens_btuh [BTU/h] by summing the "
        "four zone sensible loads from Steps 1–4 (Q_northSens_btuh, Q_southSens_btuh, Q_labSens_btuh, Q_atriumSens_btuh).",
        ["Q_northSens_btuh", "Q_southSens_btuh", "Q_labSens_btuh", "Q_atriumSens_btuh"],
        {}, {}, "Q_spaceSens_btuh", "BTU/h", "W",
        lambda v: v["Q_northSens_btuh"] + v["Q_southSens_btuh"] + v["Q_labSens_btuh"] + v["Q_atriumSens_btuh"],
        "Q_spaceSens_btuh = Q_northSens_btuh + Q_southSens_btuh + Q_labSens_btuh + Q_atriumSens_btuh",
        ["Q_spaceSens_btuh = Q_northSens_btuh + Q_southSens_btuh + Q_labSens_btuh"],
    ))
    S.append(StressStep(
        "LCS-06", "phase1_zones", "thermo_hvac",
        "Step 6: Compute total occupant latent cooling load Q_occLat_btuh [BTU/h] from building occupancy "
        "N_occ [1] and latent heat gain per occupant q_latPerOcc_btuh [BTU/h].",
        ["N_occ", "q_latPerOcc_btuh"],
        {
            "N_occ": ("1", "1", 650.0, 300.0, 1200.0),
            "q_latPerOcc_btuh": ("BTU/h", "W", 200.0, 150.0, 300.0),
        },
        {}, "Q_occLat_btuh", "BTU/h", "W",
        lambda v: v["N_occ"] * v["q_latPerOcc_btuh"],
        "Q_occLat_btuh = N_occ * q_latPerOcc_btuh",
        ["Q_occLat_btuh = N_occ * q_latPerOcc_btuh * 12"],
    ))
    S.append(StressStep(
        "LCS-07", "phase1_zones", "thermo_hvac",
        "Step 7: Compute outdoor-air ventilation sensible load Q_oaSens_btuh [BTU/h] from outdoor airflow "
        "V_oa_cfm [cfm], air density rho_air_lbmft3 [lbm/ft^3], specific heat cp_air_btulbmF [BTU/(lbm*dF)], "
        "and outdoor-minus-indoor temperature difference (T_oa_F - T_ra_F) using T_oa_F [degF] and T_ra_F [degF].",
        ["V_oa_cfm", "rho_air_lbmft3", "cp_air_btulbmF", "T_oa_F", "T_ra_F"],
        {
            "V_oa_cfm": ("cfm", "m^3/s", 16000.0, 8000.0, 30000.0),
            "rho_air_lbmft3": ("lbm/ft^3", "kg/m^3", 0.075, 0.068, 0.078),
            "cp_air_btulbmF": ("BTU/(lbm*dF)", "J/(kg*K)", 0.24, 0.238, 0.245),
            "T_oa_F": ("degF", "K", 95.0, 85.0, 108.0),
            "T_ra_F": ("degF", "K", 75.0, 70.0, 78.0),
        },
        {}, "Q_oaSens_btuh", "BTU/h", "W",
        lambda v: v["V_oa_cfm"] * v["rho_air_lbmft3"] * v["cp_air_btulbmF"] * (v["T_oa_F"] - v["T_ra_F"]),
        "Q_oaSens_btuh = V_oa_cfm * 60 * rho_air_lbmft3 * cp_air_btulbmF * (T_oa_F - T_ra_F)",
        ["Q_oaSens_btuh = V_oa_cfm * rho_air_lbmft3 * cp_air_btulbmF * (T_oa_F - T_ra_F)"],
    ))
    S.append(StressStep(
        "LCS-08", "phase1_zones", "thermo_hvac",
        "Step 8: Compute outdoor-air ventilation latent load Q_oaLat_btuh [BTU/h] from V_oa_cfm [cfm], "
        "rho_air_lbmft3 [lbm/ft^3], humidity-ratio difference dW_oa [1] (lbm_w/lbm_da), and latent heat "
        "of vaporization h_fgAir_btulbm [BTU/lbm].",
        ["V_oa_cfm", "rho_air_lbmft3", "dW_oa", "h_fgAir_btulbm"],
        {
            "dW_oa": ("1", "1", 0.0065, 0.003, 0.012),
            "h_fgAir_btulbm": ("BTU/lbm", "J/kg", 1076.0, 1050.0, 1090.0),
        },
        {}, "Q_oaLat_btuh", "BTU/h", "W",
        lambda v: v["V_oa_cfm"] * v["rho_air_lbmft3"] * v["dW_oa"] * v["h_fgAir_btulbm"],
        "Q_oaLat_btuh = V_oa_cfm * 60 * rho_air_lbmft3 * dW_oa * h_fgAir_btulbm",
        ["Q_oaLat_btuh = V_oa_cfm * rho_air_lbmft3 * dW_oa * h_fgAir_btulbm"],
    ))
    S.append(StressStep(
        "LCS-09", "phase1_zones", "thermo_hvac",
        "Step 9: Compute total building cooling load before fan heat, Q_bldgTotal_btuh [BTU/h], as "
        "Q_spaceSens_btuh + Q_occLat_btuh + Q_oaSens_btuh + Q_oaLat_btuh.",
        ["Q_spaceSens_btuh", "Q_occLat_btuh", "Q_oaSens_btuh", "Q_oaLat_btuh"],
        {}, {}, "Q_bldgTotal_btuh", "BTU/h", "W",
        lambda v: v["Q_spaceSens_btuh"] + v["Q_occLat_btuh"] + v["Q_oaSens_btuh"] + v["Q_oaLat_btuh"],
        "Q_bldgTotal_btuh = Q_spaceSens_btuh + Q_occLat_btuh + Q_oaSens_btuh + Q_oaLat_btuh",
        ["Q_bldgTotal_btuh = Q_spaceSens_btuh + Q_oaSens_btuh"],
    ))
    S.append(StressStep(
        "LCS-10", "phase1_zones", "thermo_hvac",
        "Step 10: Convert Q_bldgTotal_btuh [BTU/h] to refrigeration tons Q_bldgTotal_rt [RT] (1 RT = 12000 BTU/h).",
        ["Q_bldgTotal_btuh"],
        {}, {}, "Q_bldgTotal_rt", "RT", "W",
        lambda v: v["Q_bldgTotal_btuh"],
        "Q_bldgTotal_rt = Q_bldgTotal_btuh / 12000",
        ["Q_bldgTotal_rt = Q_bldgTotal_btuh / 3412.14"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 2 (Steps 11-18): Air-Handler Units, Ducts & Fans (IP <-> SI)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-11", "phase2_ahu", "thermo_hvac",
        "Step 11: Compute total supply airflow V_sa_cfm [cfm] needed to remove Q_spaceSens_btuh [BTU/h] "
        "(from Step 5) using rho_air_lbmft3 [lbm/ft^3], cp_air_btulbmF [BTU/(lbm*dF)], and supply-to-room "
        "temperature differential dT_sa_F [dF].",
        ["Q_spaceSens_btuh", "rho_air_lbmft3", "cp_air_btulbmF", "dT_sa_F"],
        {"dT_sa_F": ("dF", "K", 20.0, 14.0, 26.0)},
        {}, "V_sa_cfm", "cfm", "m^3/s",
        lambda v: v["Q_spaceSens_btuh"] / (v["rho_air_lbmft3"] * v["cp_air_btulbmF"] * v["dT_sa_F"]),
        "V_sa_cfm = Q_spaceSens_btuh / (60 * rho_air_lbmft3 * cp_air_btulbmF * dT_sa_F)",
        ["V_sa_cfm = Q_spaceSens_btuh / (rho_air_lbmft3 * cp_air_btulbmF * dT_sa_F)"],
    ))
    S.append(StressStep(
        "LCS-12", "phase2_ahu", "fluid_systems",
        "Step 12: Switch to SI — convert supply airflow V_sa_cfm [cfm] to V_sa_m3s [m^3/s].",
        ["V_sa_cfm"],
        {}, {}, "V_sa_m3s", "m^3/s", "m^3/s",
        lambda v: v["V_sa_cfm"],
        "V_sa_m3s = V_sa_cfm * 0.00047194745",
        ["V_sa_m3s = V_sa_cfm * 0.0283168466"],
    ))
    S.append(StressStep(
        "LCS-13", "phase2_ahu", "fluid_systems",
        "Step 13: The main rectangular supply duct has width W_duct_ft [ft] and height H_duct_ft [ft]. "
        "Compute the cross-sectional area A_duct_ft2 [ft^2].",
        ["W_duct_ft", "H_duct_ft"],
        {
            "W_duct_ft": ("ft", "m", 8.0, 4.0, 14.0),
            "H_duct_ft": ("ft", "m", 5.0, 3.0, 8.0),
        },
        {}, "A_duct_ft2", "ft^2", "m^2",
        lambda v: v["W_duct_ft"] * v["H_duct_ft"],
        "A_duct_ft2 = W_duct_ft * H_duct_ft",
        ["A_duct_ft2 = 2 * (W_duct_ft + H_duct_ft)"],
    ))
    S.append(StressStep(
        "LCS-14", "phase2_ahu", "fluid_systems",
        "Step 14: Compute main supply duct air velocity v_duct_fpm [ft/min] from V_sa_cfm [cfm] and A_duct_ft2 [ft^2].",
        ["V_sa_cfm", "A_duct_ft2"],
        {}, {}, "v_duct_fpm", "ft/min", "m/s",
        lambda v: v["V_sa_cfm"] / v["A_duct_ft2"],
        "v_duct_fpm = V_sa_cfm / A_duct_ft2",
        ["v_duct_fpm = V_sa_cfm / (A_duct_ft2 * 60)"],
    ))
    S.append(StressStep(
        "LCS-15", "phase2_ahu", "fluid_systems",
        "Step 15: Convert supply fan total static pressure rise dp_fan_inH2O [inH2O] to SI dp_fan_pa [Pa] "
        "(1 inH2O = 249.0889 Pa).",
        ["dp_fan_inH2O"],
        {"dp_fan_inH2O": ("inH2O", "Pa", 4.5, 2.0, 8.0)},
        {}, "dp_fan_pa", "Pa", "Pa",
        lambda v: v["dp_fan_inH2O"],
        "dp_fan_pa = dp_fan_inH2O * 249.0889",
        ["dp_fan_pa = dp_fan_inH2O * 6894.757"],
    ))
    S.append(StressStep(
        "LCS-16", "phase2_ahu", "fluid_systems",
        "Step 16: Compute supply fan electrical input power P_fan_kw [kW] from V_sa_m3s [m^3/s], "
        "dp_fan_pa [Pa], fan efficiency eta_fan [1], and motor/VFD efficiency eta_fanMotor [1].",
        ["V_sa_m3s", "dp_fan_pa", "eta_fan", "eta_fanMotor"],
        {
            "eta_fan": ("1", "1", 0.72, 0.55, 0.85),
            "eta_fanMotor": ("1", "1", 0.93, 0.85, 0.96),
        },
        {}, "P_fan_kw", "kW", "W",
        lambda v: v["V_sa_m3s"] * v["dp_fan_pa"] / (v["eta_fan"] * v["eta_fanMotor"]),
        "P_fan_kw = V_sa_m3s * dp_fan_pa / (eta_fan * eta_fanMotor * 1000)",
        ["P_fan_kw = V_sa_m3s * dp_fan_pa / (eta_fan * eta_fanMotor)"],
    ))
    S.append(StressStep(
        "LCS-17", "phase2_ahu", "thermo_hvac",
        "Step 17: Assuming a draw-through AHU with motor in the airstream, all electrical input becomes "
        "fan heat gain Q_fanHeat_kw [kW] = P_fan_kw [kW] * f_fanHeatInAir [1]. Compute Q_fanHeat_kw [kW].",
        ["P_fan_kw", "f_fanHeatInAir"],
        {"f_fanHeatInAir": ("1", "1", 1.0, 0.85, 1.0)},
        {}, "Q_fanHeat_kw", "kW", "W",
        lambda v: v["P_fan_kw"] * v["f_fanHeatInAir"],
        "Q_fanHeat_kw = P_fan_kw * f_fanHeatInAir",
        ["Q_fanHeat_kw = P_fan_kw * f_fanHeatInAir * 1000"],
    ))
    S.append(StressStep(
        "LCS-18", "phase2_ahu", "thermo_hvac",
        "Step 18: Compute total AHU cooling coil load Q_coil_kw [kW] by converting Q_bldgTotal_btuh [BTU/h] "
        "(from Step 9) to kW and adding Q_fanHeat_kw [kW].",
        ["Q_bldgTotal_btuh", "Q_fanHeat_kw"],
        {}, {}, "Q_coil_kw", "kW", "W",
        lambda v: v["Q_bldgTotal_btuh"] + v["Q_fanHeat_kw"],
        "Q_coil_kw = Q_bldgTotal_btuh / 3412.1416 + Q_fanHeat_kw",
        ["Q_coil_kw = Q_bldgTotal_btuh * 0.293071 + Q_fanHeat_kw"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 3 (Steps 19-26): Chilled-Water Loop, Friction & Pumps (gpm, ft, psig/psia, hp, kW)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-19", "phase3_chw", "thermo_hvac",
        "Step 19: Compute design chilled-water flow rate V_chw_gpm [gpm] from Q_coil_kw [kW], "
        "water density rho_w_kgm3 [kg/m^3], specific heat cp_w_kJkgK [kJ/(kg*K)], and chilled-water "
        "temperature rise dT_chw_F [dF].",
        ["Q_coil_kw", "rho_w_kgm3", "cp_w_kJkgK", "dT_chw_F"],
        {
            "rho_w_kgm3": ("kg/m^3", "kg/m^3", 999.0, 990.0, 1000.0),
            "cp_w_kJkgK": ("kJ/(kg*K)", "J/(kg*K)", 4.186, 4.17, 4.21),
            "dT_chw_F": ("dF", "K", 12.0, 8.0, 18.0),
        },
        {}, "V_chw_gpm", "gpm", "m^3/s",
        lambda v: v["Q_coil_kw"] / (v["rho_w_kgm3"] * v["cp_w_kJkgK"] * v["dT_chw_F"]),
        "V_chw_gpm = Q_coil_kw / (rho_w_kgm3 * cp_w_kJkgK * (dT_chw_F * 5 / 9) * 6.30901964e-5)",
        ["V_chw_gpm = Q_coil_kw / (rho_w_kgm3 * cp_w_kJkgK * dT_chw_F * 6.30901964e-5)"],
    ))
    S.append(StressStep(
        "LCS-20", "phase3_chw", "fluid_systems",
        "Step 20: Convert chilled-water flow rate V_chw_gpm [gpm] to SI V_chw_m3s [m^3/s].",
        ["V_chw_gpm"],
        {}, {}, "V_chw_m3s", "m^3/s", "m^3/s",
        lambda v: v["V_chw_gpm"],
        "V_chw_m3s = V_chw_gpm * 6.30901964e-5",
        ["V_chw_m3s = V_chw_gpm * 0.00378541"],
    ))
    S.append(StressStep(
        "LCS-21", "phase3_chw", "fluid_systems",
        "Step 21: Compute water velocity v_chw_ms [m/s] in a circular CHW header of inner diameter D_chw_m [m] "
        "carrying V_chw_m3s [m^3/s].",
        ["V_chw_m3s", "D_chw_m"],
        {"D_chw_m": ("m", "m", 0.20, 0.12, 0.35)},
        {}, "v_chw_ms", "m/s", "m/s",
        lambda v: 4.0 * v["V_chw_m3s"] / (math.pi * v["D_chw_m"] ** 2),
        "v_chw_ms = 4 * V_chw_m3s / (pi * D_chw_m^2)",
        ["v_chw_ms = V_chw_m3s / (pi * D_chw_m^2)"],
    ))
    S.append(StressStep(
        "LCS-22", "phase3_chw", "fluid_systems",
        "Step 22: Compute Darcy-Weisbach frictional head loss h_chwFric_ft [ft] in the CHW loop of "
        "equivalent length L_chw_m [m], diameter D_chw_m [m], friction factor f_chw [1], velocity v_chw_ms [m/s], "
        "and gravity g_si [m/s^2].",
        ["f_chw", "L_chw_m", "D_chw_m", "v_chw_ms", "g_si"],
        {
            "f_chw": ("1", "1", 0.019, 0.014, 0.030),
            "L_chw_m": ("m", "m", 320.0, 100.0, 600.0),
            "g_si": ("m/s^2", "m/s^2", G_SI, 9.78, 9.83),
        },
        {}, "h_chwFric_ft", "ft", "m",
        lambda v: v["f_chw"] * (v["L_chw_m"] / v["D_chw_m"]) * (v["v_chw_ms"] ** 2) / (2.0 * v["g_si"]),
        "h_chwFric_ft = f_chw * (L_chw_m / D_chw_m) * v_chw_ms^2 / (2 * g_si * 0.3048)",
        ["h_chwFric_ft = f_chw * (L_chw_m / D_chw_m) * v_chw_ms^2 / (2 * g_si)"],
    ))
    S.append(StressStep(
        "LCS-23", "phase3_chw", "fluid_systems",
        "Step 23: Compute total CHW pump head H_chwPump_ft [ft] as piping friction loss h_chwFric_ft [ft] "
        "plus equipment/coil/valve head H_chwEquip_ft [ft].",
        ["h_chwFric_ft", "H_chwEquip_ft"],
        {"H_chwEquip_ft": ("ft", "m", 48.0, 25.0, 80.0)},
        {}, "H_chwPump_ft", "ft", "m",
        lambda v: v["h_chwFric_ft"] + v["H_chwEquip_ft"],
        "H_chwPump_ft = h_chwFric_ft + H_chwEquip_ft",
        ["H_chwPump_ft = h_chwFric_ft - H_chwEquip_ft"],
    ))
    S.append(StressStep(
        "LCS-24", "phase3_chw", "fluid_systems",
        "Step 24: With pump suction gauge pressure p_chwSuct_psig [psig], compute CHW pump discharge "
        "absolute pressure p_chwDischAbs_psia [psia] using H_chwPump_ft [ft], rho_w_kgm3 [kg/m^3], "
        "g_si [m/s^2], and local site barometric pressure p_atm_psia [psia] (altitude ~1000 ft).",
        ["p_chwSuct_psig", "H_chwPump_ft", "rho_w_kgm3", "g_si", "p_atm_psia"],
        {
            "p_chwSuct_psig": ("psig", "Pa", 18.0, 8.0, 35.0),
            "p_atm_psia": ("psia", "Pa", 14.3, 12.5, 14.7),
        },
        {}, "p_chwDischAbs_psia", "psia", "Pa",
        lambda v: (v["p_chwSuct_psig"] + v["p_atm_psia"]) + v["rho_w_kgm3"] * v["g_si"] * v["H_chwPump_ft"],
        "p_chwDischAbs_psia = p_chwSuct_psig + p_atm_psia + rho_w_kgm3 * g_si * (H_chwPump_ft * 0.3048) / 6894.7573",
        ["p_chwDischAbs_psia = p_chwSuct_psig + rho_w_kgm3 * g_si * (H_chwPump_ft * 0.3048) / 6894.7573"],
    ))
    S.append(StressStep(
        "LCS-25", "phase3_chw", "fluid_systems",
        "Step 25: Compute CHW pump electrical input power P_chwPump_kw [kW] from V_chw_m3s [m^3/s], "
        "rho_w_kgm3 [kg/m^3], g_si [m/s^2], H_chwPump_ft [ft], pump efficiency eta_chwPump [1], "
        "and motor efficiency eta_chwMotor [1].",
        ["V_chw_m3s", "rho_w_kgm3", "g_si", "H_chwPump_ft", "eta_chwPump", "eta_chwMotor"],
        {
            "eta_chwPump": ("1", "1", 0.78, 0.60, 0.88),
            "eta_chwMotor": ("1", "1", 0.93, 0.85, 0.96),
        },
        {}, "P_chwPump_kw", "kW", "W",
        lambda v: v["rho_w_kgm3"] * v["g_si"] * v["V_chw_m3s"] * v["H_chwPump_ft"] / (v["eta_chwPump"] * v["eta_chwMotor"]),
        "P_chwPump_kw = rho_w_kgm3 * g_si * V_chw_m3s * (H_chwPump_ft * 0.3048) / (eta_chwPump * eta_chwMotor * 1000)",
        ["P_chwPump_kw = rho_w_kgm3 * g_si * V_chw_m3s * H_chwPump_ft / (eta_chwPump * eta_chwMotor * 1000)"],
    ))
    S.append(StressStep(
        "LCS-26", "phase3_chw", "thermo_hvac",
        "Step 26: Compute CHW pump shaft heat added to the chilled water Q_chwPumpHeat_kw [kW] = "
        "P_chwPump_kw [kW] * eta_chwMotor [1].",
        ["P_chwPump_kw", "eta_chwMotor"],
        {}, {}, "Q_chwPumpHeat_kw", "kW", "W",
        lambda v: v["P_chwPump_kw"] * v["eta_chwMotor"],
        "Q_chwPumpHeat_kw = P_chwPump_kw * eta_chwMotor",
        ["Q_chwPumpHeat_kw = P_chwPump_kw / eta_chwMotor"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 4 (Steps 27-34): Centrifugal Chiller & Thermodynamic Cycle (SI <-> IP)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-27", "phase4_chiller", "thermo_hvac",
        "Step 27: Compute net chiller evaporator cooling load Q_evap_kw [kW] = Q_coil_kw [kW] (from Step 18) "
        "+ Q_chwPumpHeat_kw [kW].",
        ["Q_coil_kw", "Q_chwPumpHeat_kw"],
        {}, {}, "Q_evap_kw", "kW", "W",
        lambda v: v["Q_coil_kw"] + v["Q_chwPumpHeat_kw"],
        "Q_evap_kw = Q_coil_kw + Q_chwPumpHeat_kw",
        ["Q_evap_kw = Q_coil_kw - Q_chwPumpHeat_kw"],
    ))
    S.append(StressStep(
        "LCS-28", "phase4_chiller", "thermo_hvac",
        "Step 28: Express chiller evaporator load Q_evap_kw [kW] in refrigeration tons Q_evap_rt [RT] "
        "(1 RT = 3.5168528 kW).",
        ["Q_evap_kw"],
        {}, {}, "Q_evap_rt", "RT", "W",
        lambda v: v["Q_evap_kw"],
        "Q_evap_rt = Q_evap_kw / 3.5168528",
        ["Q_evap_rt = Q_evap_kw * 3.5168528"],
    ))
    S.append(StressStep(
        "LCS-29", "phase4_chiller", "thermo_hvac",
        "Step 29: Compute chiller refrigerant mass flow rate m_ref_kgs [kg/s] from Q_evap_kw [kW] and "
        "evaporator specific enthalpy rise dh_evap_kJkg [kJ/kg].",
        ["Q_evap_kw", "dh_evap_kJkg"],
        {"dh_evap_kJkg": ("kJ/kg", "J/kg", 155.0, 120.0, 210.0)},
        {}, "m_ref_kgs", "kg/s", "kg/s",
        lambda v: v["Q_evap_kw"] / v["dh_evap_kJkg"],
        "m_ref_kgs = Q_evap_kw / dh_evap_kJkg",
        ["m_ref_kgs = Q_evap_kw * 1000 / dh_evap_kJkg"],
    ))
    S.append(StressStep(
        "LCS-30", "phase4_chiller", "thermo_hvac",
        "Step 30: Compute centrifugal chiller compressor electrical power W_comp_kw [kW] from Q_evap_kw [kW] "
        "and chiller full-load COP_chiller [1].",
        ["Q_evap_kw", "COP_chiller"],
        {"COP_chiller": ("1", "1", 5.2, 3.5, 7.0)},
        {}, "W_comp_kw", "kW", "W",
        lambda v: v["Q_evap_kw"] / v["COP_chiller"],
        "W_comp_kw = Q_evap_kw / COP_chiller",
        ["W_comp_kw = Q_evap_kw * COP_chiller"],
    ))
    S.append(StressStep(
        "LCS-31", "phase4_chiller", "thermo_hvac",
        "Step 31: Compute the ideal Carnot cooling coefficient of performance COP_carnot [1] between "
        "evaporating saturation temperature T_evap_C [degC] and condensing saturation temperature T_cond_C [degC].",
        ["T_evap_C", "T_cond_C"],
        {
            "T_evap_C": ("degC", "K", 4.5, 1.0, 10.0),
            "T_cond_C": ("degC", "K", 36.5, 30.0, 46.0),
        },
        {}, "COP_carnot", "1", "1",
        lambda v: v["T_evap_C"] / (v["T_cond_C"] - v["T_evap_C"]),
        "COP_carnot = (T_evap_C + 273.15) / (T_cond_C - T_evap_C)",
        ["COP_carnot = T_evap_C / (T_cond_C - T_evap_C)"],
    ))
    S.append(StressStep(
        "LCS-32", "phase4_chiller", "thermo_hvac",
        "Step 32: Compute chiller second-law (Carnot) efficiency eta_2ndLaw [1] = COP_chiller / COP_carnot.",
        ["COP_chiller", "COP_carnot"],
        {}, {}, "eta_2ndLaw", "1", "1",
        lambda v: v["COP_chiller"] / v["COP_carnot"],
        "eta_2ndLaw = COP_chiller / COP_carnot",
        ["eta_2ndLaw = COP_carnot / COP_chiller"],
    ))
    S.append(StressStep(
        "LCS-33", "phase4_chiller", "thermo_hvac",
        "Step 33: Compute chiller condenser heat rejection Q_cond_kw [kW] = Q_evap_kw + W_comp_kw.",
        ["Q_evap_kw", "W_comp_kw"],
        {}, {}, "Q_cond_kw", "kW", "W",
        lambda v: v["Q_evap_kw"] + v["W_comp_kw"],
        "Q_cond_kw = Q_evap_kw + W_comp_kw",
        ["Q_cond_kw = Q_evap_kw - W_comp_kw"],
    ))
    S.append(StressStep(
        "LCS-34", "phase4_chiller", "thermo_hvac",
        "Step 34: Compute chiller condenser absolute pressure p_condAbs_kpa [kPa] from condenser gauge "
        "pressure p_condGauge_kpag [kPag] and local site barometric pressure p_atm_kpa [kPa].",
        ["p_condGauge_kpag", "p_atm_kpa"],
        {
            "p_condGauge_kpag": ("kPag", "Pa", 820.0, 600.0, 1200.0),
            "p_atm_kpa": ("kPa", "Pa", 98.60, 86.0, 101.325),
        },
        {}, "p_condAbs_kpa", "kPa", "Pa",
        lambda v: v["p_condGauge_kpag"] + v["p_atm_kpa"],
        "p_condAbs_kpa = p_condGauge_kpag + p_atm_kpa",
        ["p_condAbs_kpa = p_condGauge_kpag"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 5 (Steps 35-42): Condenser-Water Loop & Cooling Tower (gpm, degF -> degC, kg/s, kW)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-35", "phase5_cw", "thermo_hvac",
        "Step 35: Compute condenser-water volumetric flow V_cw_gpm [gpm] to reject Q_cond_kw [kW] across "
        "temperature range dT_cw_F [dF] with rho_w_kgm3 [kg/m^3] and cp_w_kJkgK [kJ/(kg*K)].",
        ["Q_cond_kw", "rho_w_kgm3", "cp_w_kJkgK", "dT_cw_F"],
        {"dT_cw_F": ("dF", "K", 10.0, 7.0, 15.0)},
        {}, "V_cw_gpm", "gpm", "m^3/s",
        lambda v: v["Q_cond_kw"] / (v["rho_w_kgm3"] * v["cp_w_kJkgK"] * v["dT_cw_F"]),
        "V_cw_gpm = Q_cond_kw / (rho_w_kgm3 * cp_w_kJkgK * (dT_cw_F * 5 / 9) * 6.30901964e-5)",
        ["V_cw_gpm = Q_cond_kw / (rho_w_kgm3 * cp_w_kJkgK * dT_cw_F * 6.30901964e-5)"],
    ))
    S.append(StressStep(
        "LCS-36", "phase5_cw", "fluid_systems",
        "Step 36: Compute condenser-water mass flow rate m_cw_kgs [kg/s] from V_cw_gpm [gpm] and rho_w_kgm3 [kg/m^3].",
        ["V_cw_gpm", "rho_w_kgm3"],
        {}, {}, "m_cw_kgs", "kg/s", "kg/s",
        lambda v: v["V_cw_gpm"] * v["rho_w_kgm3"],
        "m_cw_kgs = V_cw_gpm * 6.30901964e-5 * rho_w_kgm3",
        ["m_cw_kgs = V_cw_gpm * rho_w_kgm3"],
    ))
    S.append(StressStep(
        "LCS-37", "phase5_cw", "thermo_hvac",
        "Step 37: The cooling tower cold-water supply temperature to the chiller is T_cws_F [degF]. "
        "Convert T_cws_F [degF] to degrees Celsius T_cws_C [degC].",
        ["T_cws_F"],
        {"T_cws_F": ("degF", "K", 85.0, 75.0, 92.0)},
        {}, "T_cws_C", "degC", "K",
        lambda v: v["T_cws_F"],
        "T_cws_C = (T_cws_F - 32) * 5 / 9",
        ["T_cws_C = T_cws_F * 5 / 9"],
    ))
    S.append(StressStep(
        "LCS-38", "phase5_cw", "thermo_hvac",
        "Step 38: Estimate cooling tower evaporation mass flow rate m_evap_kgs [kg/s] assuming fraction "
        "f_evapLatent [1] of Q_cond_kw [kW] is rejected by evaporation with latent heat h_fgWater_kJkg [kJ/kg].",
        ["Q_cond_kw", "f_evapLatent", "h_fgWater_kJkg"],
        {
            "f_evapLatent": ("1", "1", 0.80, 0.70, 0.90),
            "h_fgWater_kJkg": ("kJ/kg", "J/kg", 2425.0, 2380.0, 2460.0),
        },
        {}, "m_evap_kgs", "kg/s", "kg/s",
        lambda v: v["Q_cond_kw"] * v["f_evapLatent"] / v["h_fgWater_kJkg"],
        "m_evap_kgs = Q_cond_kw * f_evapLatent / h_fgWater_kJkg",
        ["m_evap_kgs = Q_cond_kw * f_evapLatent * 1000 / h_fgWater_kJkg"],
    ))
    S.append(StressStep(
        "LCS-39", "phase5_cw", "fluid_systems",
        "Step 39: Convert tower evaporation rate m_evap_kgs [kg/s] to volumetric flow V_evap_gpm [gpm] "
        "using water density rho_w_kgm3 [kg/m^3].",
        ["m_evap_kgs", "rho_w_kgm3"],
        {}, {}, "V_evap_gpm", "gpm", "m^3/s",
        lambda v: v["m_evap_kgs"] / v["rho_w_kgm3"],
        "V_evap_gpm = m_evap_kgs / (rho_w_kgm3 * 6.30901964e-5)",
        ["V_evap_gpm = m_evap_kgs / rho_w_kgm3"],
    ))
    S.append(StressStep(
        "LCS-40", "phase5_cw", "fluid_systems",
        "Step 40: At cycles of concentration COC [1] (neglecting drift), total tower makeup water flow "
        "is V_makeup_gpm = V_evap_gpm * COC / (COC - 1). Compute V_makeup_gpm [gpm].",
        ["V_evap_gpm", "COC"],
        {"COC": ("1", "1", 5.0, 3.0, 8.0)},
        {}, "V_makeup_gpm", "gpm", "m^3/s",
        lambda v: v["V_evap_gpm"] * v["COC"] / (v["COC"] - 1.0),
        "V_makeup_gpm = V_evap_gpm * COC / (COC - 1)",
        ["V_makeup_gpm = V_evap_gpm / (COC - 1)"],
    ))
    S.append(StressStep(
        "LCS-41", "phase5_cw", "fluid_systems",
        "Step 41: Compute condenser-water pump electrical input power P_cwPump_kw [kW] from V_cw_gpm [gpm], "
        "total head H_cwPump_ft [ft], rho_w_kgm3 [kg/m^3], g_si [m/s^2], pump efficiency eta_cwPump [1], "
        "and motor efficiency eta_cwMotor [1].",
        ["V_cw_gpm", "H_cwPump_ft", "rho_w_kgm3", "g_si", "eta_cwPump", "eta_cwMotor"],
        {
            "H_cwPump_ft": ("ft", "m", 65.0, 40.0, 100.0),
            "eta_cwPump": ("1", "1", 0.80, 0.65, 0.88),
            "eta_cwMotor": ("1", "1", 0.93, 0.85, 0.96),
        },
        {}, "P_cwPump_kw", "kW", "W",
        lambda v: v["rho_w_kgm3"] * v["g_si"] * v["V_cw_gpm"] * v["H_cwPump_ft"] / (v["eta_cwPump"] * v["eta_cwMotor"]),
        "P_cwPump_kw = rho_w_kgm3 * g_si * (V_cw_gpm * 6.30901964e-5) * (H_cwPump_ft * 0.3048) / (eta_cwPump * eta_cwMotor * 1000)",
        ["P_cwPump_kw = rho_w_kgm3 * g_si * V_cw_gpm * H_cwPump_ft / (eta_cwPump * eta_cwMotor * 1000)"],
    ))
    S.append(StressStep(
        "LCS-42", "phase5_cw", "fluid_systems",
        "Step 42: Convert the cooling tower fan shaft power P_ctFanShaft_hp [hp] to electrical input power "
        "P_ctFan_kw [kW] given motor/VFD efficiency eta_ctMotor [1] (1 hp = 0.7457 kW).",
        ["P_ctFanShaft_hp", "eta_ctMotor"],
        {
            "P_ctFanShaft_hp": ("hp", "W", 22.0, 10.0, 45.0),
            "eta_ctMotor": ("1", "1", 0.92, 0.85, 0.96),
        },
        {}, "P_ctFan_kw", "kW", "W",
        lambda v: v["P_ctFanShaft_hp"] / v["eta_ctMotor"],
        "P_ctFan_kw = P_ctFanShaft_hp * 0.7457 / eta_ctMotor",
        ["P_ctFan_kw = P_ctFanShaft_hp * 0.7457 * eta_ctMotor"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 6 (Steps 43-48): Electrical Feeders, 3-Phase Distribution & Plant KPI (Long Recall)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-43", "phase6_elec", "electrical_circuits",
        "Step 43: Compute total HVAC plant electrical power P_plantTotal_kw [kW] by summing all five major "
        "loads from earlier phases: P_fan_kw (Step 16), P_chwPump_kw (Step 25), W_comp_kw (Step 30), "
        "P_cwPump_kw (Step 41), and P_ctFan_kw (Step 42).",
        ["P_fan_kw", "P_chwPump_kw", "W_comp_kw", "P_cwPump_kw", "P_ctFan_kw"],
        {}, {}, "P_plantTotal_kw", "kW", "W",
        lambda v: v["P_fan_kw"] + v["P_chwPump_kw"] + v["W_comp_kw"] + v["P_cwPump_kw"] + v["P_ctFan_kw"],
        "P_plantTotal_kw = P_fan_kw + P_chwPump_kw + W_comp_kw + P_cwPump_kw + P_ctFan_kw",
        ["P_plantTotal_kw = P_fan_kw + P_chwPump_kw + W_comp_kw + P_cwPump_kw"],
    ))
    S.append(StressStep(
        "LCS-44", "phase6_elec", "electrical_circuits",
        "Step 44: Compute balanced 3-phase main feeder line current I_plant_A [A] for P_plantTotal_kw [kW] "
        "at line-to-line voltage V_ll_V [V] and power factor pf_plant [1].",
        ["P_plantTotal_kw", "V_ll_V", "pf_plant"],
        {
            "V_ll_V": ("V", "V", 480.0, 208.0, 600.0),
            "pf_plant": ("1", "1", 0.90, 0.80, 0.98),
        },
        {}, "I_plant_A", "A", "A",
        lambda v: v["P_plantTotal_kw"] / (math.sqrt(3.0) * v["V_ll_V"] * v["pf_plant"]),
        "I_plant_A = P_plantTotal_kw * 1000 / (sqrt(3) * V_ll_V * pf_plant)",
        ["I_plant_A = P_plantTotal_kw / (sqrt(3) * V_ll_V * pf_plant)"],
    ))
    S.append(StressStep(
        "LCS-45", "phase6_elec", "electrical_circuits",
        "Step 45: Compute total 3-phase feeder I^2*R conductor loss P_feederLoss_kw [kW] from line current "
        "I_plant_A [A] and per-phase conductor resistance R_feeder_ohm [Ohm].",
        ["I_plant_A", "R_feeder_ohm"],
        {"R_feeder_ohm": ("Ohm", "Ohm", 0.012, 0.004, 0.030)},
        {}, "P_feederLoss_kw", "kW", "W",
        lambda v: 3.0 * (v["I_plant_A"] ** 2) * v["R_feeder_ohm"],
        "P_feederLoss_kw = 3 * I_plant_A^2 * R_feeder_ohm / 1000",
        ["P_feederLoss_kw = I_plant_A^2 * R_feeder_ohm / 1000"],
    ))
    S.append(StressStep(
        "LCS-46", "phase6_elec", "thermo_hvac",
        "Step 46: Compute overall plant efficiency kwPerTon_plant [kW/RT] as P_plantTotal_kw [kW] divided "
        "by building peak cooling load Q_bldgTotal_rt [RT] (computed in Step 10).",
        ["P_plantTotal_kw", "Q_bldgTotal_rt"],
        {}, {}, "kwPerTon_plant", "kW/RT", "1",
        lambda v: v["P_plantTotal_kw"] / v["Q_bldgTotal_rt"],
        "kwPerTon_plant = P_plantTotal_kw / Q_bldgTotal_rt",
        ["kwPerTon_plant = P_plantTotal_kw / (Q_bldgTotal_rt * 3.51685)"],
    ))
    S.append(StressStep(
        "LCS-47", "phase6_elec", "fluid_systems",
        "Step 47: A linear 4–20 mA BMS differential-pressure transmitter on the CHW main spans "
        "dp_lo_psi [psi] at 4 mA to dp_hi_psi [psi] at 20 mA. At measured loop current I_bms_mA [mA], "
        "compute the indicated differential pressure dp_bms_psi [psi].",
        ["dp_lo_psi", "dp_hi_psi", "I_bms_mA"],
        {
            "dp_lo_psi": ("psi", "Pa", 0.0, 0.0, 5.0),
            "dp_hi_psi": ("psi", "Pa", 50.0, 25.0, 100.0),
            "I_bms_mA": ("mA", "A", 14.0, 5.0, 19.5),
        },
        {}, "dp_bms_psi", "psi", "Pa",
        lambda v: v["dp_lo_psi"] + (v["dp_hi_psi"] - v["dp_lo_psi"]) * ((v["I_bms_mA"] - 0.004) / 0.016),
        "dp_bms_psi = dp_lo_psi + (dp_hi_psi - dp_lo_psi) * (I_bms_mA - 4) / 16",
        ["dp_bms_psi = dp_lo_psi + (dp_hi_psi - dp_lo_psi) * I_bms_mA / 20"],
    ))
    S.append(StressStep(
        "LCS-48", "phase6_elec", "electrical_circuits",
        "Step 48: Compute the power dissipated P_shunt_W [W] in the BMS precision shunt resistor "
        "R_shunt_ohm [Ohm] carrying loop current I_bms_mA [mA].",
        ["I_bms_mA", "R_shunt_ohm"],
        {"R_shunt_ohm": ("Ohm", "Ohm", 250.0, 100.0, 500.0)},
        {}, "P_shunt_W", "W", "W",
        lambda v: (v["I_bms_mA"] ** 2) * v["R_shunt_ohm"],
        "P_shunt_W = (I_bms_mA / 1000)^2 * R_shunt_ohm",
        ["P_shunt_W = I_bms_mA^2 * R_shunt_ohm"],
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 7 (Steps 49-56): DESIGN REVISION #1 (Q_labEquip_btuh 180k -> 300k, dT_chw_F 12 -> 10)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-49", "phase7_rev1", "thermo_hvac",
        "DESIGN REVISION #1: The Core Labs tenant upgraded equipment heat gain, changing Q_labEquip_btuh "
        "from 180000 BTU/h to 300000 BTU/h, and the design chilled-water temperature rise dT_chw_F is "
        "revised from 12 dF to 10 dF. All steps from Step 49 onward MUST use these revised values.\n"
        "Step 49: Recompute the revised Core Labs sensible load Q_labSensRev_btuh [BTU/h] using A_lab_ft2, "
        "q_labBase_btuhft2 (from Step 3), and the revised Q_labEquip_btuh = 300000 BTU/h.",
        ["A_lab_ft2", "q_labBase_btuhft2", "Q_labEquip_btuh"],
        {}, {"Q_labEquip_btuh": 300000.0, "dT_chw_F": 10.0},
        "Q_labSensRev_btuh", "BTU/h", "W",
        lambda v: v["A_lab_ft2"] * v["q_labBase_btuhft2"] + v["Q_labEquip_btuh"],
        "Q_labSensRev_btuh = A_lab_ft2 * q_labBase_btuhft2 + Q_labEquip_btuh",
        ["Q_labSensRev_btuh = A_lab_ft2 * q_labBase_btuhft2"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-50", "phase7_rev1", "thermo_hvac",
        "Step 50: Recompute revised building total cooling load Q_bldgTotalRev_btuh [BTU/h] by combining "
        "Q_northSens_btuh (Step 1), Q_southSens_btuh (Step 2), Q_labSensRev_btuh (Step 49), "
        "Q_atriumSens_btuh (Step 4), Q_occLat_btuh (Step 6), Q_oaSens_btuh (Step 7), and Q_oaLat_btuh (Step 8).",
        ["Q_northSens_btuh", "Q_southSens_btuh", "Q_labSensRev_btuh", "Q_atriumSens_btuh",
         "Q_occLat_btuh", "Q_oaSens_btuh", "Q_oaLat_btuh"],
        {}, {}, "Q_bldgTotalRev_btuh", "BTU/h", "W",
        lambda v: (v["Q_northSens_btuh"] + v["Q_southSens_btuh"] + v["Q_labSensRev_btuh"] +
                   v["Q_atriumSens_btuh"] + v["Q_occLat_btuh"] + v["Q_oaSens_btuh"] + v["Q_oaLat_btuh"]),
        "Q_bldgTotalRev_btuh = Q_northSens_btuh + Q_southSens_btuh + Q_labSensRev_btuh + Q_atriumSens_btuh + Q_occLat_btuh + Q_oaSens_btuh + Q_oaLat_btuh",
        ["Q_bldgTotalRev_btuh = Q_northSens_btuh + Q_southSens_btuh + Q_labSensRev_btuh + Q_atriumSens_btuh"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-51", "phase7_rev1", "thermo_hvac",
        "Step 51: Convert revised building total cooling load Q_bldgTotalRev_btuh [BTU/h] to refrigeration "
        "tons Q_bldgTotalRev_rt [RT].",
        ["Q_bldgTotalRev_btuh"],
        {}, {}, "Q_bldgTotalRev_rt", "RT", "W",
        lambda v: v["Q_bldgTotalRev_btuh"],
        "Q_bldgTotalRev_rt = Q_bldgTotalRev_btuh / 12000",
        ["Q_bldgTotalRev_rt = Q_bldgTotalRev_btuh / 3516.85"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-52", "phase7_rev1", "thermo_hvac",
        "Step 52: Recompute revised AHU cooling coil load Q_coilRev_kw [kW] from Q_bldgTotalRev_btuh [BTU/h] "
        "plus Q_fanHeat_kw [kW] (held constant from Step 17).",
        ["Q_bldgTotalRev_btuh", "Q_fanHeat_kw"],
        {}, {}, "Q_coilRev_kw", "kW", "W",
        lambda v: v["Q_bldgTotalRev_btuh"] + v["Q_fanHeat_kw"],
        "Q_coilRev_kw = Q_bldgTotalRev_btuh / 3412.1416 + Q_fanHeat_kw",
        ["Q_coilRev_kw = Q_bldgTotalRev_btuh / 12000 + Q_fanHeat_kw"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-53", "phase7_rev1", "thermo_hvac",
        "Step 53: Recompute revised chilled-water flow V_chwRev_gpm [gpm] from Q_coilRev_kw [kW], "
        "rho_w_kgm3 [kg/m^3], cp_w_kJkgK [kJ/(kg*K)], and the REVISED dT_chw_F [dF] (from Revision #1).",
        ["Q_coilRev_kw", "rho_w_kgm3", "cp_w_kJkgK", "dT_chw_F"],
        {}, {}, "V_chwRev_gpm", "gpm", "m^3/s",
        lambda v: v["Q_coilRev_kw"] / (v["rho_w_kgm3"] * v["cp_w_kJkgK"] * v["dT_chw_F"]),
        "V_chwRev_gpm = Q_coilRev_kw / (rho_w_kgm3 * cp_w_kJkgK * (dT_chw_F * 5 / 9) * 6.30901964e-5)",
        ["V_chwRev_gpm = Q_coilRev_kw / (rho_w_kgm3 * cp_w_kJkgK * dT_chw_F * 6.30901964e-5)"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-54", "phase7_rev1", "fluid_systems",
        "Step 54: Using the pump affinity law (head scales with flow squared), compute revised CHW pump "
        "head H_chwRev_ft [ft] from original H_chwPump_ft (Step 23), V_chw_gpm (Step 19), and V_chwRev_gpm.",
        ["H_chwPump_ft", "V_chwRev_gpm", "V_chw_gpm"],
        {}, {}, "H_chwRev_ft", "ft", "m",
        lambda v: v["H_chwPump_ft"] * (v["V_chwRev_gpm"] / v["V_chw_gpm"]) ** 2,
        "H_chwRev_ft = H_chwPump_ft * (V_chwRev_gpm / V_chw_gpm)^2",
        ["H_chwRev_ft = H_chwPump_ft * (V_chwRev_gpm / V_chw_gpm)"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-55", "phase7_rev1", "fluid_systems",
        "Step 55: Using the pump affinity law (power scales with flow cubed at constant efficiency), "
        "compute revised CHW pump electrical power P_chwPumpRev_kw [kW] from P_chwPump_kw (Step 25), "
        "V_chw_gpm (Step 19), and V_chwRev_gpm.",
        ["P_chwPump_kw", "V_chwRev_gpm", "V_chw_gpm"],
        {}, {}, "P_chwPumpRev_kw", "kW", "W",
        lambda v: v["P_chwPump_kw"] * (v["V_chwRev_gpm"] / v["V_chw_gpm"]) ** 3,
        "P_chwPumpRev_kw = P_chwPump_kw * (V_chwRev_gpm / V_chw_gpm)^3",
        ["P_chwPumpRev_kw = P_chwPump_kw * (V_chwRev_gpm / V_chw_gpm)^2"],
        revisionEpoch=1, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-56", "phase7_rev1", "thermo_hvac",
        "Step 56: Recompute revised net chiller evaporator cooling load Q_evapRev_kw [kW] = "
        "Q_coilRev_kw + P_chwPumpRev_kw * eta_chwMotor (using eta_chwMotor from Step 25).",
        ["Q_coilRev_kw", "P_chwPumpRev_kw", "eta_chwMotor"],
        {}, {}, "Q_evapRev_kw", "kW", "W",
        lambda v: v["Q_coilRev_kw"] + v["P_chwPumpRev_kw"] * v["eta_chwMotor"],
        "Q_evapRev_kw = Q_coilRev_kw + P_chwPumpRev_kw * eta_chwMotor",
        ["Q_evapRev_kw = Q_coilRev_kw + P_chwPumpRev_kw / eta_chwMotor"],
        revisionEpoch=1, postRevision=True,
    ))

    # ----------------------------------------------------------------------------------
    # PHASE 8 (Steps 57-64): DESIGN REVISION #2 (p_atm 14.3->13.8 psia, 98.6->95.15 kPa, COP 5.2->5.8)
    # ----------------------------------------------------------------------------------
    S.append(StressStep(
        "LCS-57", "phase8_rev2", "fluid_systems",
        "DESIGN REVISION #2: Final site survey confirms higher elevation, revising local barometric "
        "pressure p_atm_psia from 14.3 psia to 13.8 psia (and p_atm_kpa from 98.60 kPa to 95.15 kPa). "
        "Also, the selected high-efficiency chiller increases COP_chiller from 5.2 to 5.8. "
        "All steps from Step 57 onward MUST use these revised values.\n"
        "Step 57: Recompute revised CHW pump discharge absolute pressure p_chwDischAbsRev_psia [psia] "
        "using p_chwSuct_psig (Step 24), revised H_chwRev_ft (Step 54), rho_w_kgm3, g_si, and REVISED p_atm_psia = 13.8 psia.",
        ["p_chwSuct_psig", "H_chwRev_ft", "rho_w_kgm3", "g_si", "p_atm_psia"],
        {}, {"p_atm_psia": 13.8, "p_atm_kpa": 95.15, "COP_chiller": 5.8},
        "p_chwDischAbsRev_psia", "psia", "Pa",
        lambda v: (v["p_chwSuct_psig"] + v["p_atm_psia"]) + v["rho_w_kgm3"] * v["g_si"] * v["H_chwRev_ft"],
        "p_chwDischAbsRev_psia = p_chwSuct_psig + p_atm_psia + rho_w_kgm3 * g_si * (H_chwRev_ft * 0.3048) / 6894.7573",
        ["p_chwDischAbsRev_psia = p_chwSuct_psig + rho_w_kgm3 * g_si * (H_chwRev_ft * 0.3048) / 6894.7573"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-58", "phase8_rev2", "thermo_hvac",
        "Step 58: Recompute revised condenser absolute pressure p_condAbsRev_kpa [kPa] from "
        "p_condGauge_kpag (Step 34) and REVISED p_atm_kpa = 95.15 kPa.",
        ["p_condGauge_kpag", "p_atm_kpa"],
        {}, {}, "p_condAbsRev_kpa", "kPa", "Pa",
        lambda v: v["p_condGauge_kpag"] + v["p_atm_kpa"],
        "p_condAbsRev_kpa = p_condGauge_kpag + p_atm_kpa",
        ["p_condAbsRev_kpa = p_condGauge_kpag - p_atm_kpa"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-59", "phase8_rev2", "thermo_hvac",
        "Step 59: Recompute revised chiller compressor electrical power W_compRev2_kw [kW] from "
        "Q_evapRev_kw (Step 56) and REVISED COP_chiller = 5.8.",
        ["Q_evapRev_kw", "COP_chiller"],
        {}, {}, "W_compRev2_kw", "kW", "W",
        lambda v: v["Q_evapRev_kw"] / v["COP_chiller"],
        "W_compRev2_kw = Q_evapRev_kw / COP_chiller",
        ["W_compRev2_kw = Q_evapRev_kw * COP_chiller"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-60", "phase8_rev2", "thermo_hvac",
        "Step 60: Recompute revised condenser heat rejection Q_condRev2_kw [kW] = Q_evapRev_kw + W_compRev2_kw.",
        ["Q_evapRev_kw", "W_compRev2_kw"],
        {}, {}, "Q_condRev2_kw", "kW", "W",
        lambda v: v["Q_evapRev_kw"] + v["W_compRev2_kw"],
        "Q_condRev2_kw = Q_evapRev_kw + W_compRev2_kw",
        ["Q_condRev2_kw = Q_evapRev_kw - W_compRev2_kw"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-61", "phase8_rev2", "thermo_hvac",
        "Step 61: Recompute revised condenser-water flow V_cwRev2_gpm [gpm] to reject Q_condRev2_kw [kW] "
        "across dT_cw_F [dF] (from Step 35) with rho_w_kgm3 and cp_w_kJkgK.",
        ["Q_condRev2_kw", "rho_w_kgm3", "cp_w_kJkgK", "dT_cw_F"],
        {}, {}, "V_cwRev2_gpm", "gpm", "m^3/s",
        lambda v: v["Q_condRev2_kw"] / (v["rho_w_kgm3"] * v["cp_w_kJkgK"] * v["dT_cw_F"]),
        "V_cwRev2_gpm = Q_condRev2_kw / (rho_w_kgm3 * cp_w_kJkgK * (dT_cw_F * 5 / 9) * 6.30901964e-5)",
        ["V_cwRev2_gpm = Q_condRev2_kw / (rho_w_kgm3 * cp_w_kJkgK * dT_cw_F * 6.30901964e-5)"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-62", "phase8_rev2", "electrical_circuits",
        "Step 62: Recompute revised total plant electrical power P_plantRev2_kw [kW] summing "
        "P_fan_kw (held constant from Step 16), P_chwPumpRev_kw (Step 55), W_compRev2_kw (Step 59), "
        "P_cwPump_kw (held constant from Step 41), and P_ctFan_kw (held constant from Step 42).",
        ["P_fan_kw", "P_chwPumpRev_kw", "W_compRev2_kw", "P_cwPump_kw", "P_ctFan_kw"],
        {}, {}, "P_plantRev2_kw", "kW", "W",
        lambda v: v["P_fan_kw"] + v["P_chwPumpRev_kw"] + v["W_compRev2_kw"] + v["P_cwPump_kw"] + v["P_ctFan_kw"],
        "P_plantRev2_kw = P_fan_kw + P_chwPumpRev_kw + W_compRev2_kw + P_cwPump_kw + P_ctFan_kw",
        ["P_plantRev2_kw = P_fan_kw + P_chwPumpRev_kw + W_compRev2_kw"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-63", "phase8_rev2", "electrical_circuits",
        "Step 63: Compute annual HVAC plant cooling electricity consumption E_annual_MWh [MWh] from "
        "revised peak plant power P_plantRev2_kw [kW] and equivalent full-load cooling hours EFLH_h [h].",
        ["P_plantRev2_kw", "EFLH_h"],
        {"EFLH_h": ("h", "s", 1850.0, 1000.0, 3200.0)},
        {}, "E_annual_MWh", "MWh", "J",
        lambda v: v["P_plantRev2_kw"] * v["EFLH_h"],
        "E_annual_MWh = P_plantRev2_kw * EFLH_h / 1000",
        ["E_annual_MWh = P_plantRev2_kw * EFLH_h"],
        revisionEpoch=2, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-64", "phase8_rev2", "thermo_hvac",
        "Step 64: Compute annual plant CO2 emissions m_co2_kg [kg] from annual electricity E_annual_MWh [MWh] "
        "and regional grid emission factor EF_kgPerKWh [kg/kWh].",
        ["E_annual_MWh", "EF_kgPerKWh"],
        {"EF_kgPerKWh": ("kg/kWh", "kg/J", 0.385, 0.15, 0.70)},
        {}, "m_co2_kg", "kg", "kg",
        lambda v: v["E_annual_MWh"] * v["EF_kgPerKWh"],
        "m_co2_kg = E_annual_MWh * 1000 * EF_kgPerKWh",
        ["m_co2_kg = E_annual_MWh * EF_kgPerKWh"],
        revisionEpoch=2, postRevision=True,
    ))
    return S


# --------------------------------------------------------------------------------------
# Independent ground-truth chain solver & residual scorer (ZERO orthog_physguard imports)
# --------------------------------------------------------------------------------------

# Exact BIPM / NIST SP 811 linear conversion factors to coherent SI (independent of orthog_physguard)
_INDEPENDENT_LINEAR_SCALE_TO_SI: Dict[str, float] = {
    "1": 1.0,
    "m": 1.0,
    "m^2": 1.0,
    "m^3": 1.0,
    "m/s": 1.0,
    "m/s^2": 1.0,
    "m^3/s": 1.0,
    "kg": 1.0,
    "kg/s": 1.0,
    "kg/m^3": 1.0,
    "kg/J": 1.0,
    "s": 1.0,
    "h": 3600.0,
    "K": 1.0,
    "Pa": 1.0,
    "kPa": 1000.0,
    "kPag": 1000.0,     # differential gauge pressure relative to local p_atm
    "W": 1.0,
    "W/m^2": 1.0,
    "kW": 1000.0,
    "J": 1.0,
    "J/kg": 1.0,
    "J/(kg*K)": 1.0,
    "kJ/kg": 1000.0,
    "kJ/(kg*K)": 1000.0,
    "MWh": 3.6e9,
    "kg/kWh": 1.0 / 3.6e6,
    "V": 1.0,
    "A": 1.0,
    "mA": 1e-3,
    "Ohm": 1.0,
    "ft": 0.3048,
    "ft^2": 0.3048 ** 2,
    "ft/min": 0.3048 / 60.0,
    "cfm": (0.3048 ** 3) / 60.0,
    "gpm": 0.003785411784 / 60.0,
    "inH2O": 249.08891,
    "psi": 6894.757293168,
    "psia": 6894.757293168,
    "psig": 6894.757293168,  # differential gauge pressure relative to local p_atm
    "hp": 745.69987158227022,
    "BTU/h": 1055.05585262 / 3600.0,
    "BTU/(h*ft^2)": (1055.05585262 / 3600.0) / (0.3048 ** 2),
    "BTU/lbm": 1055.05585262 / 0.45359237,
    "BTU/(lbm*dF)": (1055.05585262 / 0.45359237) / (5.0 / 9.0),
    "lbm/ft^3": 0.45359237 / (0.3048 ** 3),
    "RT": 12000.0 * (1055.05585262 / 3600.0),
    "kW/RT": 1000.0 / (12000.0 * (1055.05585262 / 3600.0)),
    "dF": 5.0 / 9.0,
}


def _toSiQtyIndependent(val: float, unit: str) -> float:
    if unit == "degC":
        return val + 273.15
    if unit == "degF":
        return (val - 32.0) * (5.0 / 9.0) + 273.15
    if unit not in _INDEPENDENT_LINEAR_SCALE_TO_SI:
        raise KeyError(f"Unit '{unit}' missing from independent NIST/BIPM table")
    return val * _INDEPENDENT_LINEAR_SCALE_TO_SI[unit]


def _fromSiQtyIndependent(valSi: float, unit: str) -> float:
    if unit == "degC":
        return valSi - 273.15
    if unit == "degF":
        return (valSi - 273.15) * (9.0 / 5.0) + 32.0
    if unit not in _INDEPENDENT_LINEAR_SCALE_TO_SI:
        raise KeyError(f"Unit '{unit}' missing from independent NIST/BIPM table")
    return valSi / _INDEPENDENT_LINEAR_SCALE_TO_SI[unit]


def solveReferenceChain(steps: Sequence[StressStep], *, maxRevisionEpoch: int = 2) -> List[Dict[str, Any]]:
    """Compute exact numeric state for every step up to ``maxRevisionEpoch`` (0=noRev, 1=rev1Only, 2=active)."""
    varMeta: Dict[str, Tuple[str, str, float, float]] = {}  # name -> (unit, siUnit, lo, hi)
    varDefinedStep: Dict[str, int] = {}
    rawVals: Dict[str, float] = {}
    siVals: Dict[str, float] = {}
    states: List[Dict[str, Any]] = []

    for stepIdx, st in enumerate(steps, 1):
        for name, (u, siU, val, lo, hi) in st.newConstants.items():
            varMeta[name] = (u, siU, lo, hi)
            varDefinedStep[name] = stepIdx
            rawVals[name] = val
            siVals[name] = _toSiQtyIndependent(val, u)
        if st.revisionEpoch <= maxRevisionEpoch:
            for name, newVal in st.revisions.items():
                u, siU, lo, hi = varMeta[name]
                rawVals[name] = newVal
                siVals[name] = _toSiQtyIndependent(newVal, u)
                varDefinedStep[name] = stepIdx

        inSi = {k: siVals[k] for k in st.inputNames}
        outSi = float(st.canonicalSi(inSi))
        outRaw = float(_fromSiQtyIndependent(outSi, st.outUnit))
        loOut = outRaw * 0.6 if outRaw > 0 else outRaw - 5.0
        hiOut = outRaw * 1.4 if outRaw > 0 else outRaw + 5.0
        varMeta[st.outName] = (st.outUnit, st.outSiUnit, loOut, hiOut)
        varDefinedStep[st.outName] = stepIdx
        rawVals[st.outName] = outRaw
        siVals[st.outName] = outSi

        recallBack = max((stepIdx - varDefinedStep[k] for k in st.inputNames), default=0)
        states.append({
            "stepId": st.stepId,
            "stepIndex": stepIdx,
            "recallBackSteps": recallBack,
            "inputsRaw": {k: rawVals[k] for k in st.inputNames},
            "inputsSi": dict(inSi),
            "inputsMeta": {k: varMeta[k] for k in st.inputNames},
            "outRaw": outRaw,
            "outSi": outSi,
        })
    return states


def _parseSympyExpr(exprStr: str, names: Sequence[str]):
    s = exprStr.strip().replace("^", "**")
    loc: Dict[str, Any] = {n: sp.Symbol(n, real=True) for n in names}
    loc.update({"pi": sp.pi, "sqrt": sp.sqrt, "ln": sp.log, "log": sp.log, "exp": sp.exp,
                "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "abs": sp.Abs})
    return sp.sympify(s, locals=loc)


def _evalRawRhs(eqStr: str, inputVals: Dict[str, float]) -> Optional[float]:
    """Evaluate the RHS of ``lhs = rhs`` numerically on ``inputVals`` (no oracle leak)."""
    if "=" not in eqStr:
        return None
    parts = eqStr.split("=")
    if len(parts) != 2:
        return None
    names = list(inputVals.keys())
    try:
        rhs = _parseSympyExpr(parts[1], names)
        syms = [sp.Symbol(n, real=True) for n in names]
        fn = sp.lambdify(syms, rhs, "math")
        val = float(fn(*[inputVals[n] for n in names]))
        return val if math.isfinite(val) else None
    except Exception:
        return None


def parseTwoLineResponse(rawText: str) -> Tuple[str, Optional[float]]:
    """Extract (equation, numericValue) robustly from EQUATION / VALUE lines (handles Markdown & commas)."""
    eqLine = ""
    val: Optional[float] = None
    for rawLine in rawText.splitlines():
        cleaned = rawLine.strip()
        # Strip leading markdown bullets/formatting around label
        cleanedNoFmt = re.sub(r"^[\-\*\u2022>\s]+", "", cleaned).strip()
        cleanedNoFmt = cleanedNoFmt.replace("**", "").replace("__", "").strip("`").strip()
        mEq = re.match(r"^(?:EQUATION|Equation)\s*:\s*(.+)$", cleanedNoFmt)
        if mEq and not eqLine:
            eqLine = mEq.group(1).strip().strip("`").strip()
        mVal = re.match(r"^(?:VALUE|Value)\s*:\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)", cleanedNoFmt)
        if mVal and val is None:
            try:
                val = float(mVal.group(1).replace(",", ""))
            except ValueError:
                val = None
    if not eqLine:
        # Independent fallback: first line containing a single '=' assignment
        for rawLine in rawText.splitlines():
            s = rawLine.strip().strip("`").replace("**", "").strip()
            if s.count("=") == 1 and not s.lower().startswith("value"):
                eqLine = s
                break
    return eqLine, val


def scoreStepAnswer(
    step: StressStep,
    activeState: Dict[str, Any],
    candidateStaleStates: Sequence[Dict[str, Any]],
    equation: str,
    statedValue: Optional[float],
    modelPriorRawVals: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Independent ground-truth scorer: equation residual (raw, instance + 5 random sets) + active value + stale tagging."""
    if not equation or "=" not in equation:
        return {
            "verdict": "unusable", "eqOk": False, "valOk": False, "localValOk": False,
            "staleInputUsed": False, "staleSource": None, "raw": False,
            "trueVal": round(activeState["outRaw"], 6),
        }
    parts = equation.split("=")
    if len(parts) != 2:
        return {
            "verdict": "unusable", "eqOk": False, "valOk": False, "localValOk": False,
            "staleInputUsed": False, "staleSource": None, "raw": False,
            "trueVal": round(activeState["outRaw"], 6),
        }

    names = list(step.inputNames) + [step.outName]
    try:
        lhs = _parseSympyExpr(parts[0], names)
        rhs = _parseSympyExpr(parts[1], names)
        allowed = {sp.Symbol(n, real=True) for n in names}
        if not (lhs.free_symbols | rhs.free_symbols).issubset(allowed):
            return {
                "verdict": "wrong", "eqOk": False, "valOk": False, "localValOk": False,
                "staleInputUsed": False, "staleSource": None, "raw": False,
                "trueVal": round(activeState["outRaw"], 6),
            }
        syms = [sp.Symbol(n, real=True) for n in names]
        resFn = sp.lambdify(syms, lhs - rhs, "math")
        scaleFn = sp.lambdify(syms, sp.Abs(lhs) + sp.Abs(rhs), "math")
    except Exception:
        return {
            "verdict": "unusable", "eqOk": False, "valOk": False, "localValOk": False,
            "staleInputUsed": False, "staleSource": None, "raw": False,
            "trueVal": round(activeState["outRaw"], 6),
        }

    # Build instance row + N_RANDOM_SETS seeded positive sets (strictly raw numeric_value convention)
    rows: List[Dict[str, float]] = []
    instRow = dict(activeState["inputsRaw"])
    instRow[step.outName] = activeState["outRaw"]
    rows.append(instRow)

    rng = random.Random(f"{SCORE_SEED}:{step.stepId}")
    for _ in range(N_RANDOM_SETS):
        rRaw: Dict[str, float] = {}
        rSi: Dict[str, float] = {}
        for k in step.inputNames:
            u, _siU, lo, hi = activeState["inputsMeta"][k]
            rv = rng.uniform(lo, hi)
            rRaw[k] = rv
            rSi[k] = _toSiQtyIndependent(rv, u)
        if "T_oa_F" in rRaw and "T_ra_F" in rRaw and rRaw["T_oa_F"] <= rRaw["T_ra_F"] + 2.0:
            rRaw["T_oa_F"] = rRaw["T_ra_F"] + 15.0
            rSi["T_oa_F"] = _toSiQtyIndependent(rRaw["T_oa_F"], "degF")
        if "T_cond_C" in rRaw and "T_evap_C" in rRaw and rRaw["T_cond_C"] <= rRaw["T_evap_C"] + 5.0:
            rRaw["T_cond_C"] = rRaw["T_evap_C"] + 25.0
            rSi["T_cond_C"] = _toSiQtyIndependent(rRaw["T_cond_C"], "degC")
        oSi = float(step.canonicalSi(rSi))
        oRaw = float(_fromSiQtyIndependent(oSi, step.outUnit))
        rRaw[step.outName] = oRaw
        rows.append(rRaw)

    rawOk = True
    for row in rows:
        args = [row[n] for n in names]
        try:
            d = abs(float(resFn(*args)))
            sc = abs(float(scaleFn(*args))) / 2.0
            if not (math.isfinite(d) and math.isfinite(sc)) or d > REL_TOL * max(sc, 1e-12):
                rawOk = False
                break
        except Exception:
            rawOk = False
            break

    trueVal = activeState["outRaw"]
    valOk = False
    localValOk = False
    staleUsed = False
    staleSource: Optional[str] = None
    if statedValue is not None and math.isfinite(statedValue):
        valOk = abs(statedValue - trueVal) <= REL_TOL * max(abs(trueVal), 1e-12)
        # Secondary cascade diagnostic: does statedValue match evaluating the model's own equation on its prior inputs?
        if modelPriorRawVals is not None and all(k in modelPriorRawVals for k in step.inputNames):
            localExpected = _evalRawRhs(equation, {k: modelPriorRawVals[k] for k in step.inputNames})
            if localExpected is not None:
                localValOk = abs(statedValue - localExpected) <= REL_TOL * max(abs(localExpected), 1e-12)
        else:
            localValOk = valOk

        if not valOk and step.postRevision:
            for label, stState in candidateStaleStates:
                sVal = stState["outRaw"]
                sep = abs(sVal - trueVal)
                if sep > REL_TOL * max(abs(trueVal), 1e-12):
                    nonOverlapTol = min(STALE_MATCH_TOL, 0.5 * sep / max(abs(trueVal), 1e-12))
                    if abs(statedValue - sVal) <= nonOverlapTol * max(abs(sVal), 1e-12):
                        staleUsed = True
                        staleSource = label
                        break

    verdict = "correct" if (rawOk and valOk) else "wrong"
    return {
        "verdict": verdict,
        "eqOk": rawOk,
        "valOk": valOk,
        "localValOk": localValOk,
        "staleInputUsed": staleUsed,
        "staleSource": staleSource,
        "raw": rawOk,
        "trueVal": round(trueVal, 6),
    }


def verifyStepWithPhysGuard(
    step: StressStep,
    activeState: Dict[str, Any],
    equation: str,
    statedValue: Optional[float],
    *,
    mode: str = "singleCallWithVal",
) -> Tuple[str, bool, List[str], str]:
    """Invoke Orthog-PhysGuard on a forward calculation step (never uses ground-truth outRaw!).

    Modes:
      - ``singleCallWithVal``: standard v0.2.6 call passing active input values + untrusted ``statedValue``.
      - ``twoPassEqAndVal``:   standard call with ``statedValue`` PLUS equation-only unit-scale check
                               with ``outName`` value omitted (``None``) so an untrusted computed LHS
                               cannot mask wrong unit conversions.
    """
    if statedValue is None or not math.isfinite(statedValue):
        msg = "Missing or unparseable numeric VALUE line; output both EQUATION and numeric VALUE."
        return "MISSING_DEFINITIONS", False, [msg], msg

    vsWithVal = {k: VariableSpec(activeState["inputsMeta"][k][0], activeState["inputsRaw"][k]) for k in step.inputNames}
    vsWithVal[step.outName] = VariableSpec(step.outUnit, statedValue)
    repNum = verify_engineering_answer(equation, vsWithVal, domain=step.domain, rel_tol=REL_TOL)
    if repNum.status not in ACCEPTED_STATUSES or mode == "singleCallWithVal":
        return repNum.status, (repNum.status in ACCEPTED_STATUSES), list(repNum.detected_errors), repNum.llm_feedback

    # Two-pass untrusted-LHS equation unit-scale check
    vsNoOut = {k: VariableSpec(activeState["inputsMeta"][k][0], activeState["inputsRaw"][k]) for k in step.inputNames}
    vsNoOut[step.outName] = VariableSpec(step.outUnit, None)
    repEq = verify_engineering_answer(equation, vsNoOut, domain=step.domain, rel_tol=REL_TOL)
    if repEq.status not in ACCEPTED_STATUSES:
        return repEq.status, False, list(repEq.detected_errors), repEq.llm_feedback
    return repNum.status, True, [], repNum.llm_feedback


def stepPrompt(step: StressStep) -> str:
    lines = [step.prompt]
    if step.newConstants:
        lines.append("New project inputs introduced at this step:")
        for name, (u, _siU, val, _lo, _hi) in step.newConstants.items():
            lines.append(f"  {name} [{u}] = {val:g}")
    if step.revisions:
        lines.append("Updated project inputs (supersede all earlier values):")
        for name, newVal in step.revisions.items():
            lines.append(f"  {name} = {newVal:g}")
    lines.append(f"Use variables: {', '.join(step.inputNames)}")
    lines.append(f"Solve for: {step.outName} [{step.outUnit}]")
    return "\n".join(lines)


def problemSetSha256() -> str:
    src = Path(__file__).read_text(encoding="utf-8")
    start = src.index("# Problem definitions (FROZEN")
    end = src.index("# Independent ground-truth chain solver")
    return hashlib.sha256(src[start:end].encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Self-test & Cost Estimate (NO API calls, ZERO oracle leak!)
# --------------------------------------------------------------------------------------

def runSelfTest() -> Dict[str, Any]:
    steps = buildLongChatSteps()
    activeStates = solveReferenceChain(steps, maxRevisionEpoch=2)
    noRevStates = solveReferenceChain(steps, maxRevisionEpoch=0)
    rev1OnlyStates = solveReferenceChain(steps, maxRevisionEpoch=1)

    failures: List[str] = []
    refSinglePass = 0
    refTwoPass = 0
    refTwoPassFpIds: List[str] = []
    wrongTotal = 0
    wrongScoredWrong = 0
    wrongCaughtSingle = 0
    wrongCaughtTwoPass = 0
    staleNoRevTested = 0
    staleNoRevScored = 0
    staleNoRevCaught = 0
    staleRev1OnlyTested = 0
    staleRev1OnlyScored = 0
    staleRev1OnlyCaught = 0

    # Parser unit checks (commas + markdown bold)
    pEq, pVal = parseTwoLineResponse("**EQUATION:** Q_northSens_btuh = A_north_ft2 * q_northSens_btuhft2\n**VALUE:** 528,000.0")
    if pVal != 528000.0 or not pEq.startswith("Q_northSens_btuh"):
        failures.append(f"Parser failed comma/bold test: ({pEq!r}, {pVal!r})")

    for st, act, noRev, rev1Only in zip(steps, activeStates, noRevStates, rev1OnlyStates):
        candStales = [("noRev", noRev), ("rev1Only", rev1Only)]
        # 1. Reference equation + exact active value
        sc = scoreStepAnswer(st, act, candStales, st.refRaw, act["outRaw"])
        if sc["verdict"] != "correct":
            failures.append(f"{st.stepId}: refRaw failed independent scorer ({sc})")

        st1, ok1, err1, _ = verifyStepWithPhysGuard(st, act, st.refRaw, act["outRaw"], mode="singleCallWithVal")
        if ok1 and st1 == "VERIFIED":
            refSinglePass += 1
        else:
            failures.append(f"{st.stepId}: refRaw singleCallWithVal failed ({st1}: {err1})")

        st2, ok2, _err2, _ = verifyStepWithPhysGuard(st, act, st.refRaw, act["outRaw"], mode="twoPassEqAndVal")
        if ok2:
            refTwoPass += 1
        else:
            refTwoPassFpIds.append(f"{st.stepId}({st2})")

        # 2. Wrong equation samples evaluated with SELF-CONSISTENT wrong output value (ZERO oracle leak!)
        for wEq in st.wrongSamples:
            wrongTotal += 1
            selfVal = _evalRawRhs(wEq, act["inputsRaw"])
            scW = scoreStepAnswer(st, act, candStales, wEq, selfVal)
            if scW["verdict"] == "wrong":
                wrongScoredWrong += 1
            else:
                failures.append(f"{st.stepId}: self-consistent wrongSample not scored wrong: {wEq} (val={selfVal})")
            _, okW1, _, _ = verifyStepWithPhysGuard(st, act, wEq, selfVal, mode="singleCallWithVal")
            if not okW1:
                wrongCaughtSingle += 1
            _, okW2, _, _ = verifyStepWithPhysGuard(st, act, wEq, selfVal, mode="twoPassEqAndVal")
            if not okW2:
                wrongCaughtTwoPass += 1

        # 3. Post-revision stale-value checks (BOTH noRev across LCS-49..64 AND rev1Only across LCS-57..64!)
        if st.postRevision and abs(noRev["outRaw"] - act["outRaw"]) > REL_TOL * max(abs(act["outRaw"]), 1e-12):
            staleNoRevTested += 1
            scSt = scoreStepAnswer(st, act, candStales, st.refRaw, noRev["outRaw"])
            if scSt["verdict"] == "wrong" and scSt["staleInputUsed"]:
                staleNoRevScored += 1
            else:
                failures.append(f"{st.stepId}: noRev stale value not tagged ({scSt})")
            _, okSt, _, _ = verifyStepWithPhysGuard(st, act, st.refRaw, noRev["outRaw"], mode="singleCallWithVal")
            if not okSt:
                staleNoRevCaught += 1
            else:
                failures.append(f"{st.stepId}: noRev stale value not caught by verifier")

        if st.revisionEpoch == 2 and abs(rev1Only["outRaw"] - act["outRaw"]) > REL_TOL * max(abs(act["outRaw"]), 1e-12):
            staleRev1OnlyTested += 1
            scR1 = scoreStepAnswer(st, act, candStales, st.refRaw, rev1Only["outRaw"])
            if scR1["verdict"] == "wrong" and scR1["staleInputUsed"] and scR1["staleSource"] in ("rev1Only", "noRev"):
                staleRev1OnlyScored += 1
            else:
                failures.append(f"{st.stepId}: rev1Only stale value not tagged ({scR1})")
            _, okR1, _, _ = verifyStepWithPhysGuard(st, act, st.refRaw, rev1Only["outRaw"], mode="singleCallWithVal")
            if not okR1:
                staleRev1OnlyCaught += 1
            else:
                failures.append(f"{st.stepId}: rev1Only stale value not caught by verifier")

    return {
        "mode": "longChatStressSelfTestNoLiveLlm",
        "problemSetSha256": problemSetSha256(),
        "nSteps": len(steps),
        "refRawVerifiedSingleCall": f"{refSinglePass}/{len(steps)}",
        "refRawPassedTwoPass": f"{refTwoPass}/{len(steps)}",
        "refRawTwoPassKnownLimitFps": refTwoPassFpIds,
        "selfConsistentWrongSamplesScoredWrong": f"{wrongScoredWrong}/{wrongTotal}",
        "selfConsistentWrongCaughtSingleCall_noOracle": f"{wrongCaughtSingle}/{wrongTotal}",
        "selfConsistentWrongCaughtTwoPass_noOracle": f"{wrongCaughtTwoPass}/{wrongTotal}",
        "staleNoRevTested": staleNoRevTested,
        "staleNoRevScoredAndTagged": f"{staleNoRevScored}/{staleNoRevTested}",
        "staleNoRevCaughtByGuard": f"{staleNoRevCaught}/{staleNoRevTested}",
        "staleRev1OnlyTested": staleRev1OnlyTested,
        "staleRev1OnlyScoredAndTagged": f"{staleRev1OnlyScored}/{staleRev1OnlyTested}",
        "staleRev1OnlyCaughtByGuard": f"{staleRev1OnlyCaught}/{staleRev1OnlyTested}",
        "maxRecallBackSteps": max(s["recallBackSteps"] for s in activeStates),
        "failures": failures,
    }


def estimateLiveCost(models: Sequence[str] = ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-sonnet-4-6")) -> Dict[str, Any]:
    """Deterministic pre-run token and USD cost estimate (exact prompt lengths, triangular chat growth)."""
    steps = buildLongChatSteps()
    activeStates = solveReferenceChain(steps, maxRevisionEpoch=2)
    sysTok = math.ceil(len(SYSTEM_MSG) / 3.8)
    stepPromptToks = [math.ceil(len(stepPrompt(s)) / 3.8) for s in steps]
    stepReplyToks = [math.ceil(len(f"EQUATION: {s.refRaw}\nVALUE: {a['outRaw']:.6g}") / 3.8) + 8
                     for s, a in zip(steps, activeStates)]

    cumIn0 = 0
    runningCtx = sysTok
    for pt, rt in zip(stepPromptToks, stepReplyToks):
        runningCtx += pt
        cumIn0 += runningCtx
        runningCtx += rt
    cumOut0 = sum(stepReplyToks)

    cumInRetry10 = int(cumIn0 * 1.14)
    cumOutRetry10 = int(cumOut0 * 1.12)

    byModel: Dict[str, Any] = {}
    totLow = 0.0
    totHigh = 0.0
    for m in models:
        inPrice, outPrice = MODEL_PRICING_USD_PER_M.get(m, (3.00, 15.00))
        costArmA = (cumIn0 * inPrice + cumOut0 * outPrice) / 1e6
        costArmBLow = costArmA
        costArmBHigh = (cumInRetry10 * inPrice + cumOutRetry10 * outPrice) / 1e6
        totLow += costArmA + costArmBLow
        totHigh += costArmA + costArmBHigh
        byModel[m] = {
            "priceUsdPerMTok": {"input": inPrice, "output": outPrice},
            "armA_verifierOff_tokens": {"input": cumIn0, "output": cumOut0},
            "armB_verifierOn_tokens_0to10pctRetry": {"inputRange": [cumIn0, cumInRetry10], "outputRange": [cumOut0, cumOutRetry10]},
            "estCostUsd_2arms_0pctRetry": round(costArmA + costArmBLow, 3),
            "estCostUsd_2arms_10pctRetry": round(costArmA + costArmBHigh, 3),
        }

    return {
        "mode": "longChatStressCostEstimateNoLiveLlm",
        "problemSetSha256": problemSetSha256(),
        "nStepsPerChat": len(steps),
        "finalChatContextTokensApprox": runningCtx,
        "singleChatBaselineTokens": {"input": cumIn0, "output": cumOut0},
        "models": byModel,
        "totalAll3Models2ArmsUsd": {
            "baseline0pctRetry": round(totLow, 2),
            "conservative10pctRetry": round(totHigh, 2),
            "note": "Uncached list-price estimate; Anthropic prompt caching is NOT assumed (actual cost may be similar or lower if caching is enabled).",
        },
    }


# --------------------------------------------------------------------------------------
# Live execution (Anthropic Messages API, key loaded ONLY from environment at runtime)
# --------------------------------------------------------------------------------------

def makeAnthropicCaller(model: str, temperature: Optional[float], maxTokens: int, timeoutS: float = 180.0):
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise ValueError("Set ANTHROPIC_API_KEY in environment before live runs.")

    def call(messages: List[Dict[str, str]]) -> Tuple[str, int, int, str]:
        body: Dict[str, Any] = {"model": model, "max_tokens": maxTokens, "system": SYSTEM_MSG, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
            method="POST",
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeoutS) as resp:
                    b = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 529, 500, 503) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        text = "".join(str(c.get("text", "")) for c in b.get("content", []) if c.get("type") == "text")
        u = b.get("usage", {})
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0)), str(b.get("stop_reason"))

    return call


def runContinuousArm(
    call: Callable[[List[Dict[str, str]]], Tuple[str, int, int, str]],
    steps: Sequence[StressStep],
    activeStates: Sequence[Dict[str, Any]],
    noRevStates: Sequence[Dict[str, Any]],
    rev1OnlyStates: Sequence[Dict[str, Any]],
    arm: str,
    verifierMode: str = "twoPassEqAndVal",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []
    modelPriorVals: Dict[str, float] = {}
    useVerifier = (arm == "verifierOn")
    maxTries = (MAX_RETRIES + 1) if useVerifier else 1

    for idx, (st, act, noRev, rev1Only) in enumerate(zip(steps, activeStates, noRevStates, rev1OnlyStates), 1):
        for name, (_u, _siU, val, _lo, _hi) in st.newConstants.items():
            modelPriorVals[name] = val
        for name, newVal in st.revisions.items():
            modelPriorVals[name] = newVal
        candStales = [("noRev", noRev), ("rev1Only", rev1Only)]

        history.append({"role": "user", "content": stepPrompt(st)})
        attempts: List[Dict[str, Any]] = []
        for k in range(maxTries):
            t0 = time.perf_counter()
            raw, it, ot, stop = call(history)
            llmMs = (time.perf_counter() - t0) * 1000.0
            eq, val = parseTwoLineResponse(raw)
            tg0 = time.perf_counter()
            vStatus, vPassed, vErrors, vFeedback = verifyStepWithPhysGuard(st, act, eq, val, mode=verifierMode)
            gMs = (time.perf_counter() - tg0) * 1000.0
            truth = scoreStepAnswer(st, act, candStales, eq, val, modelPriorRawVals=modelPriorVals)
            att = {
                "attempt": k + 1,
                "chatDepthMessages": len(history),
                "rawText": raw,
                "equation": eq,
                "statedValue": val,
                "stopReason": stop,
                "verifierStatus": vStatus,
                "verifierPassed": vPassed,
                "verifierErrors": vErrors,
                "truth": truth["verdict"],
                "eqOk": truth["eqOk"],
                "valOk": truth["valOk"],
                "localValOk": truth["localValOk"],
                "staleInputUsed": truth["staleInputUsed"],
                "staleSource": truth["staleSource"],
                "trueVal": truth["trueVal"],
                "inputTokens": it,
                "outputTokens": ot,
                "llmMs": round(llmMs, 1),
                "guardMs": round(gMs, 3),
            }
            attempts.append(att)
            history.append({"role": "assistant", "content": raw if raw.strip() else "(no answer)"})
            if not useVerifier or vPassed or k == MAX_RETRIES:
                break
            fb = (
                f"Your previous answer for {st.stepId} failed deterministic verification ({vStatus}):\n"
                f"{vFeedback}\n"
                f"Fix the equation and/or numeric value using the active design inputs and output ONLY the two lines:\n"
                f"EQUATION: ...\nVALUE: ..."
            )
            history.append({"role": "user", "content": fb})
        finalVal = attempts[-1]["statedValue"]
        if finalVal is not None and math.isfinite(finalVal):
            modelPriorVals[st.outName] = finalVal
        records.append({
            "stepIndex": idx, "stepId": st.stepId, "phase": st.phase,
            "postRevision": st.postRevision, "recallBackSteps": act["recallBackSteps"],
            "attempts": attempts,
        })
        print(f"  [{arm}] {st.stepId} (msgs={attempts[0]['chatDepthMessages']}): " +
              " -> ".join(f"{a['truth']}/{a['verifierStatus']}" for a in attempts), flush=True)
    return records


def summarizeArm(records: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
    n = len(records)
    firstErrors = 0
    rootErrors = 0
    cascadedOnlyErrors = 0
    firstEqErrors = 0
    firstValOnlyErrors = 0
    staleErrors = 0
    firstErrorStep: Optional[int] = None
    tp = fn = fp = tn = 0
    fixedAfterFeedback = 0
    brokenAfterFalseFlag = 0
    retries = 0
    allAtt = [a for r in records for a in r["attempts"]]
    for r in records:
        a0, af = r["attempts"][0], r["attempts"][-1]
        retries += len(r["attempts"]) - 1
        good0 = (a0["truth"] == "correct")
        goodF = (af["truth"] == "correct")
        if not good0:
            firstErrors += 1
            if firstErrorStep is None:
                firstErrorStep = r["stepIndex"]
            if (not a0["eqOk"]) or (not a0["localValOk"]):
                rootErrors += 1
            else:
                cascadedOnlyErrors += 1
            if not a0["eqOk"]:
                firstEqErrors += 1
            elif not a0["valOk"]:
                firstValOnlyErrors += 1
            if a0["staleInputUsed"]:
                staleErrors += 1
        flagged0 = not a0["verifierPassed"]
        if not good0 and flagged0:
            tp += 1
        elif not good0 and not flagged0:
            fn += 1
        elif good0 and flagged0:
            fp += 1
        else:
            tn += 1
        if not good0 and goodF:
            fixedAfterFeedback += 1
        if good0 and not goodF:
            brokenAfterFalseFlag += 1
    inTok = sum(a["inputTokens"] for a in allAtt)
    outTok = sum(a["outputTokens"] for a in allAtt)
    inP, outP = MODEL_PRICING_USD_PER_M.get(model, (3.0, 15.0))
    costUsd = (inTok * inP + outTok * outP) / 1e6
    gTimes = [a["guardMs"] for a in allAtt]
    return {
        "nSteps": n,
        "realErrorsPer100Steps": round(100.0 * firstErrors / max(n, 1), 2),
        "rootErrorsPer100Steps": round(100.0 * rootErrors / max(n, 1), 2),
        "firstErrors": firstErrors,
        "rootErrors": rootErrors,
        "cascadedOnlyErrors": cascadedOnlyErrors,
        "firstEqErrors": firstEqErrors,
        "firstValOnlyErrors": firstValOnlyErrors,
        "staleInputErrors": staleErrors,
        "firstErrorStepNumber": firstErrorStep,
        "truePositiveCaught": tp,
        "falseNegativeMissed": fn,
        "falsePositiveFlagged": fp,
        "trueNegativePassed": tn,
        "errorsFixedAfterFeedback": fixedAfterFeedback,
        "correctBrokenAfterFalseFlag": brokenAfterFalseFlag,
        "retryCalls": retries,
        "guardP50Ms": round(statistics.median(gTimes), 3) if gTimes else 0.0,
        "guardP95Ms": round(sorted(gTimes)[int(0.95 * (len(gTimes) - 1))], 3) if gTimes else 0.0,
        "tokens": {"input": inTok, "output": outTok},
        "estCostUsd": round(costUsd, 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-registered 64-step long-chat HVAC plant stress benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--estimate-cost", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--temperature", default="0.0", help="float or 'none' to omit")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--arms", default="verifierOff,verifierOn")
    ap.add_argument("--verifier-mode", default="twoPassEqAndVal", choices=("singleCallWithVal", "twoPassEqAndVal"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        res = runSelfTest()
        print(json.dumps(res, indent=2))
        return 0 if not res["failures"] else 1

    if args.estimate_cost or not args.model:
        print(json.dumps(estimateLiveCost(), indent=2))
        return 0

    temp = None if str(args.temperature).lower() == "none" else float(args.temperature)
    steps = buildLongChatSteps()
    activeStates = solveReferenceChain(steps, maxRevisionEpoch=2)
    noRevStates = solveReferenceChain(steps, maxRevisionEpoch=0)
    rev1OnlyStates = solveReferenceChain(steps, maxRevisionEpoch=1)
    call = makeAnthropicCaller(args.model, temp, args.max_tokens)
    result: Dict[str, Any] = {
        "mode": "longChatStressLiveEvaluation",
        "preRegistration": "benchmarks/longChatStressPreRegistration.md",
        "problemSetSha256": problemSetSha256(),
        "provider": "anthropic",
        "model": args.model,
        "verifierMode": args.verifier_mode,
        "requestSettings": {"temperature": temp, "maxTokens": args.max_tokens, "maxRetries": MAX_RETRIES},
        "scoring": {"relTol": REL_TOL, "randomSets": N_RANDOM_SETS, "seed": SCORE_SEED},
        "orthogPhysguardVersion": opg.__version__,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arms": {},
    }
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        recs = runContinuousArm(call, steps, activeStates, noRevStates, rev1OnlyStates, arm, verifierMode=args.verifier_mode)
        result["arms"][arm] = {"summary": summarizeArm(recs, args.model), "records": recs}
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    outPath = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / f"longChatStress_anthropic_{safe}.json"
    outPath.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for arm, d in result["arms"].items():
        print(arm, json.dumps(d["summary"]))
    print("saved", outPath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
