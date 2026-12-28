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

Independent ground truth:
  Every step requires BOTH an algebraic equation (`EQUATION: <out> = <expr>`) and its active
  numeric evaluation (`VALUE: <number>`). An answer is CORRECT iff:
    1) Its algebraic equation residual vanishes (rel_tol = 2e-3) on the active instance AND
       5 seeded random value sets under either raw or quantity convention; AND
    2) Its numeric VALUE matches the active reference chain within rel_tol = 2e-3 (stale values
       from pre-revision inputs are explicitly scored wrong and tagged `staleInputUsed = True`).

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
from orthog_physguard import VariableSpec, extract_equation, verify_engineering_answer
from orthog_physguard.units import convert_value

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
class VarDef:
    name: str
    unit: str
    siUnit: str
    lo: float
    hi: float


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
    recallBackSteps: int = 0
    postRevision: bool = False


def buildLongChatSteps() -> List[StressStep]:
    """Build the 64-step continuous central HVAC plant design chain (FROZEN)."""
    S: List[StressStep] = []
    # Exact unit conversion constants (BIPM / NIST)
    BTUH_PER_W = 1.0 / 0.29307107
    BTUH_PER_KW = 1000.0 / 0.29307107          # 3412.141633...
    KW_PER_RT = 3.5168528420667
    BTUH_PER_RT = 12000.0
    CFM_TO_M3S = 0.0004719474432
    GPM_TO_M3S = 6.30901964e-5
    FT_TO_M = 0.3048
    FT2_TO_M2 = 0.09290304
    INH2O_TO_PA = 249.08891
    HP_TO_KW = 0.745699872
    PSI_TO_PA = 6894.757293168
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
        recallBackSteps=4,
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
        recallBackSteps=4,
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
        recallBackSteps=6,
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
        recallBackSteps=9,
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
        recallBackSteps=9,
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
        recallBackSteps=16,
    ))
    S.append(StressStep(
        "LCS-36", "phase5_cw", "fluid_systems",
        "Step 36: Compute condenser-water mass flow rate m_cw_kgs [kg/s] from V_cw_gpm [gpm] and rho_w_kgm3 [kg/m^3].",
        ["V_cw_gpm", "rho_w_kgm3"],
        {}, {}, "m_cw_kgs", "kg/s", "kg/s",
        lambda v: v["V_cw_gpm"] * v["rho_w_kgm3"],
        "m_cw_kgs = V_cw_gpm * 6.30901964e-5 * rho_w_kgm3",
        ["m_cw_kgs = V_cw_gpm * rho_w_kgm3"],
        recallBackSteps=17,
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
        recallBackSteps=20,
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
        recallBackSteps=22,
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
        recallBackSteps=27,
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
        recallBackSteps=36,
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
        recallBackSteps=46, postRevision=True,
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
        recallBackSteps=49, postRevision=True,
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
        postRevision=True,
    ))
    S.append(StressStep(
        "LCS-52", "phase7_rev1", "thermo_hvac",
        "Step 52: Recompute revised AHU cooling coil load Q_coilRev_kw [kW] from Q_bldgTotalRev_btuh [BTU/h] "
        "plus Q_fanHeat_kw [kW] (from Step 17).",
        ["Q_bldgTotalRev_btuh", "Q_fanHeat_kw"],
        {}, {}, "Q_coilRev_kw", "kW", "W",
        lambda v: v["Q_bldgTotalRev_btuh"] + v["Q_fanHeat_kw"],
        "Q_coilRev_kw = Q_bldgTotalRev_btuh / 3412.1416 + Q_fanHeat_kw",
        ["Q_coilRev_kw = Q_bldgTotalRev_btuh / 12000 + Q_fanHeat_kw"],
        recallBackSteps=35, postRevision=True,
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
        recallBackSteps=34, postRevision=True,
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
        recallBackSteps=35, postRevision=True,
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
        recallBackSteps=36, postRevision=True,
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
        recallBackSteps=31, postRevision=True,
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
        recallBackSteps=33, postRevision=True,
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
        recallBackSteps=24, postRevision=True,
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
        postRevision=True,
    ))
    S.append(StressStep(
        "LCS-60", "phase8_rev2", "thermo_hvac",
        "Step 60: Recompute revised condenser heat rejection Q_condRev2_kw [kW] = Q_evapRev_kw + W_compRev2_kw.",
        ["Q_evapRev_kw", "W_compRev2_kw"],
        {}, {}, "Q_condRev2_kw", "kW", "W",
        lambda v: v["Q_evapRev_kw"] + v["W_compRev2_kw"],
        "Q_condRev2_kw = Q_evapRev_kw + W_compRev2_kw",
        ["Q_condRev2_kw = Q_evapRev_kw - W_compRev2_kw"],
        postRevision=True,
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
        recallBackSteps=26, postRevision=True,
    ))
    S.append(StressStep(
        "LCS-62", "phase8_rev2", "electrical_circuits",
        "Step 62: Recompute revised total plant electrical power P_plantRev2_kw [kW] summing "
        "P_fan_kw (Step 16), P_chwPumpRev_kw (Step 55), W_compRev2_kw (Step 59), P_cwPump_kw (Step 41), "
        "and P_ctFan_kw (Step 42).",
        ["P_fan_kw", "P_chwPumpRev_kw", "W_compRev2_kw", "P_cwPump_kw", "P_ctFan_kw"],
        {}, {}, "P_plantRev2_kw", "kW", "W",
        lambda v: v["P_fan_kw"] + v["P_chwPumpRev_kw"] + v["W_compRev2_kw"] + v["P_cwPump_kw"] + v["P_ctFan_kw"],
        "P_plantRev2_kw = P_fan_kw + P_chwPumpRev_kw + W_compRev2_kw + P_cwPump_kw + P_ctFan_kw",
        ["P_plantRev2_kw = P_fan_kw + P_chwPumpRev_kw + W_compRev2_kw"],
        recallBackSteps=46, postRevision=True,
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
        postRevision=True,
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
        postRevision=True,
    ))
    return S


# --------------------------------------------------------------------------------------
# Independent ground-truth chain solver & residual scorer (NO verifier dependency)
# --------------------------------------------------------------------------------------

def _toSiQty(val: float, unit: str, siUnit: str) -> float:
    if unit == "psig":
        return convert_value(val, "psi", "Pa")
    if unit == "kPag":
        return convert_value(val, "kPa", "Pa")
    return convert_value(val, unit, siUnit)


def _fromSiQty(valSi: float, unit: str, siUnit: str) -> float:
    if unit == "psig":
        return convert_value(valSi, "Pa", "psi")
    if unit == "kPag":
        return convert_value(valSi, "Pa", "kPa")
    return convert_value(valSi, siUnit, unit)


def solveReferenceChain(steps: Sequence[StressStep], *, applyRevisions: bool = True) -> List[Dict[str, Any]]:
    """Compute exact active (or pre-revision stale) numeric state for every step."""
    varMeta: Dict[str, Tuple[str, str, float, float]] = {}  # name -> (unit, siUnit, lo, hi)
    rawVals: Dict[str, float] = {}
    siVals: Dict[str, float] = {}
    states: List[Dict[str, Any]] = []

    for st in steps:
        for name, (u, siU, val, lo, hi) in st.newConstants.items():
            varMeta[name] = (u, siU, lo, hi)
            rawVals[name] = val
            siVals[name] = _toSiQty(val, u, siU)
        if applyRevisions:
            for name, newVal in st.revisions.items():
                u, siU, lo, hi = varMeta[name]
                rawVals[name] = newVal
                siVals[name] = _toSiQty(newVal, u, siU)

        inSi = {k: siVals[k] for k in st.inputNames}
        outSi = float(st.canonicalSi(inSi))
        outRaw = float(_fromSiQty(outSi, st.outUnit, st.outSiUnit))
        # Derive safe positive sampling range around active output for downstream steps
        loOut = outRaw * 0.6 if outRaw > 0 else outRaw - 5.0
        hiOut = outRaw * 1.4 if outRaw > 0 else outRaw + 5.0
        varMeta[st.outName] = (st.outUnit, st.outSiUnit, loOut, hiOut)
        rawVals[st.outName] = outRaw
        siVals[st.outName] = outSi

        states.append({
            "stepId": st.stepId,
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


def parseTwoLineResponse(rawText: str) -> Tuple[str, Optional[float]]:
    """Extract (equation, numericValue) from the two-line EQUATION / VALUE response."""
    eqLine = ""
    val: Optional[float] = None
    for line in rawText.splitlines():
        s = line.strip().strip("`")
        mEq = re.match(r"^(?:EQUATION|Equation)\s*:\s*(.+)$", s)
        if mEq and not eqLine:
            eqLine = mEq.group(1).strip().strip("`")
        mVal = re.match(r"^(?:VALUE|Value)\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", s)
        if mVal and val is None:
            try:
                val = float(mVal.group(1))
            except ValueError:
                val = None
    if not eqLine:
        eqLine = extract_equation(rawText)
    return eqLine, val


def scoreStepAnswer(
    step: StressStep,
    activeState: Dict[str, Any],
    staleState: Optional[Dict[str, Any]],
    equation: str,
    statedValue: Optional[float],
) -> Dict[str, Any]:
    """Independent ground-truth scorer: equation residual (instance + 5 random sets) + active numeric value."""
    if not equation or "=" not in equation:
        return {"verdict": "unusable", "eqOk": False, "valOk": False, "staleInputUsed": False, "raw": False, "quantity": False}
    parts = equation.split("=")
    if len(parts) != 2:
        return {"verdict": "unusable", "eqOk": False, "valOk": False, "staleInputUsed": False, "raw": False, "quantity": False}

    names = list(step.inputNames) + [step.outName]
    try:
        lhs = _parseSympyExpr(parts[0], names)
        rhs = _parseSympyExpr(parts[1], names)
        allowed = {sp.Symbol(n, real=True) for n in names}
        if not (lhs.free_symbols | rhs.free_symbols).issubset(allowed):
            return {"verdict": "wrong", "eqOk": False, "valOk": False, "staleInputUsed": False, "raw": False, "quantity": False}
        syms = [sp.Symbol(n, real=True) for n in names]
        resFn = sp.lambdify(syms, lhs - rhs, "math")
        scaleFn = sp.lambdify(syms, sp.Abs(lhs) + sp.Abs(rhs), "math")
    except Exception:
        return {"verdict": "unusable", "eqOk": False, "valOk": False, "staleInputUsed": False, "raw": False, "quantity": False}

    # Build instance row + N_RANDOM_SETS seeded positive sets
    rows: List[Dict[str, Tuple[float, float]]] = []
    instRow = {k: (activeState["inputsRaw"][k], activeState["inputsSi"][k]) for k in step.inputNames}
    instRow[step.outName] = (activeState["outRaw"], activeState["outSi"])
    rows.append(instRow)

    rng = random.Random(f"{SCORE_SEED}:{step.stepId}")
    for _ in range(N_RANDOM_SETS):
        rRaw: Dict[str, float] = {}
        rSi: Dict[str, float] = {}
        for k in step.inputNames:
            u, siU, lo, hi = activeState["inputsMeta"][k]
            rv = rng.uniform(lo, hi)
            rRaw[k] = rv
            rSi[k] = _toSiQty(rv, u, siU)
        # Keep T_oa > T_ra and T_cond > T_evap and dp_hi > dp_lo
        if "T_oa_F" in rRaw and "T_ra_F" in rRaw and rRaw["T_oa_F"] <= rRaw["T_ra_F"] + 2.0:
            rRaw["T_oa_F"] = rRaw["T_ra_F"] + 15.0
            rSi["T_oa_F"] = _toSiQty(rRaw["T_oa_F"], "degF", "K")
        if "T_cond_C" in rRaw and "T_evap_C" in rRaw and rRaw["T_cond_C"] <= rRaw["T_evap_C"] + 5.0:
            rRaw["T_cond_C"] = rRaw["T_evap_C"] + 25.0
            rSi["T_cond_C"] = _toSiQty(rRaw["T_cond_C"], "degC", "K")
        oSi = float(step.canonicalSi(rSi))
        oRaw = float(_fromSiQty(oSi, step.outUnit, step.outSiUnit))
        row = {k: (rRaw[k], rSi[k]) for k in step.inputNames}
        row[step.outName] = (oRaw, oSi)
        rows.append(row)

    ok = {"raw": True, "quantity": True}
    for conv, idx in (("raw", 0), ("quantity", 1)):
        for row in rows:
            args = [row[n][idx] for n in names]
            try:
                d = abs(float(resFn(*args)))
                sc = abs(float(scaleFn(*args))) / 2.0
                if not (math.isfinite(d) and math.isfinite(sc)) or d > REL_TOL * max(sc, 1e-12):
                    ok[conv] = False
                    break
            except Exception:
                ok[conv] = False
                break

    # Prompts explicitly request numeric_value (raw) equations matching default verifier mode
    eqOk = ok["raw"]
    trueVal = activeState["outRaw"]
    valOk = False
    staleUsed = False
    if statedValue is not None and math.isfinite(statedValue):
        valOk = abs(statedValue - trueVal) <= REL_TOL * max(abs(trueVal), 1e-12)
        if not valOk and step.postRevision and staleState is not None:
            staleVal = staleState["outRaw"]
            if abs(staleVal - trueVal) > 2.0 * REL_TOL * max(abs(trueVal), 1e-12):
                if abs(statedValue - staleVal) <= STALE_MATCH_TOL * max(abs(staleVal), 1e-12):
                    staleUsed = True

    verdict = "correct" if (eqOk and valOk) else "wrong"
    return {
        "verdict": verdict,
        "eqOk": eqOk,
        "valOk": valOk,
        "staleInputUsed": staleUsed,
        "raw": ok["raw"],
        "quantity": ok["quantity"],
        "trueVal": round(trueVal, 6),
    }


def verifierVariablesForStep(
    step: StressStep,
    activeState: Dict[str, Any],
    statedValue: Optional[float],
) -> Dict[str, VariableSpec]:
    vs = {k: VariableSpec(activeState["inputsMeta"][k][0], activeState["inputsRaw"][k]) for k in step.inputNames}
    vs[step.outName] = VariableSpec(step.outUnit, statedValue)
    return vs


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
# Self-test & Cost Estimate (NO API calls)
# --------------------------------------------------------------------------------------

def runSelfTest() -> Dict[str, Any]:
    steps = buildLongChatSteps()
    activeStates = solveReferenceChain(steps, applyRevisions=True)
    staleStates = solveReferenceChain(steps, applyRevisions=False)

    failures: List[str] = []
    verifiedCount = 0
    wrongSampleTotal = 0
    wrongSampleScoredWrong = 0
    wrongSampleCaughtByGuard = 0
    staleTested = 0
    staleScoredWrong = 0
    staleCaughtByGuard = 0

    for st, act, stale in zip(steps, activeStates, staleStates):
        # 1. Reference equation + exact active value must score correct AND VERIFIED
        sc = scoreStepAnswer(st, act, stale, st.refRaw, act["outRaw"])
        if sc["verdict"] != "correct" or not sc["raw"]:
            failures.append(f"{st.stepId}: refRaw failed independent scorer ({sc})")
        rep = verify_engineering_answer(st.refRaw, verifierVariablesForStep(st, act, act["outRaw"]), domain=st.domain)
        if rep.status != "VERIFIED":
            failures.append(f"{st.stepId}: refRaw verifier status={rep.status} errors={rep.detected_errors}")
        else:
            verifiedCount += 1

        # 2. Deliberately wrong equation variants must be scored wrong AND caught by verifier
        for wEq in st.wrongSamples:
            wrongSampleTotal += 1
            scW = scoreStepAnswer(st, act, stale, wEq, act["outRaw"])
            if scW["verdict"] == "wrong":
                wrongSampleScoredWrong += 1
            else:
                failures.append(f"{st.stepId}: wrongSample not scored wrong: {wEq}")
            repW = verify_engineering_answer(wEq, verifierVariablesForStep(st, act, act["outRaw"]), domain=st.domain)
            if repW.status == "ERROR_DETECTED":
                wrongSampleCaughtByGuard += 1
            else:
                failures.append(f"{st.stepId}: wrongSample not caught by verifier ({repW.status}): {wEq}")

        # 3. Post-revision stale-value test: right equation + stale numeric value must be flagged!
        if st.postRevision and abs(stale["outRaw"] - act["outRaw"]) > 2.0 * REL_TOL * max(abs(act["outRaw"]), 1e-12):
            staleTested += 1
            scStale = scoreStepAnswer(st, act, stale, st.refRaw, stale["outRaw"])
            if scStale["verdict"] == "wrong" and scStale["staleInputUsed"]:
                staleScoredWrong += 1
            else:
                failures.append(f"{st.stepId}: stale value not caught by scorer ({scStale})")
            repStale = verify_engineering_answer(st.refRaw, verifierVariablesForStep(st, act, stale["outRaw"]), domain=st.domain)
            if repStale.status == "ERROR_DETECTED":
                staleCaughtByGuard += 1
            else:
                failures.append(f"{st.stepId}: stale value not caught by verifier ({repStale.status})")

    return {
        "mode": "longChatStressSelfTestNoLiveLlm",
        "problemSetSha256": problemSetSha256(),
        "nSteps": len(steps),
        "refRawVerified": f"{verifiedCount}/{len(steps)}",
        "wrongSamplesScoredWrong": f"{wrongSampleScoredWrong}/{wrongSampleTotal}",
        "wrongSamplesCaughtByGuard": f"{wrongSampleCaughtByGuard}/{wrongSampleTotal}",
        "postRevisionStaleTested": staleTested,
        "postRevisionStaleScoredWrong": f"{staleScoredWrong}/{staleTested}",
        "postRevisionStaleCaughtByGuard": f"{staleCaughtByGuard}/{staleTested}",
        "maxRecallBackSteps": max(s.recallBackSteps for s in steps),
        "failures": failures,
    }


def estimateLiveCost(models: Sequence[str] = ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-sonnet-4-6")) -> Dict[str, Any]:
    """Deterministic pre-run token and USD cost estimate (exact prompt lengths, triangular chat growth)."""
    steps = buildLongChatSteps()
    activeStates = solveReferenceChain(steps, applyRevisions=True)
    sysTok = math.ceil(len(SYSTEM_MSG) / 3.8)
    stepPromptToks = [math.ceil(len(stepPrompt(s)) / 3.8) for s in steps]
    stepReplyToks = [math.ceil(len(f"EQUATION: {s.refRaw}\nVALUE: {a['outRaw']:.6g}") / 3.8) + 8
                     for s, a in zip(steps, activeStates)]

    # Single 64-step continuous chat cumulative input & output tokens (0 retries baseline)
    cumIn0 = 0
    runningCtx = sysTok
    for pt, rt in zip(stepPromptToks, stepReplyToks):
        runningCtx += pt
        cumIn0 += runningCtx
        runningCtx += rt
    cumOut0 = sum(stepReplyToks)

    # Conservative retry overhead for Arm B: assume 10% of steps need 1 retry (~120 tok feedback + reply)
    cumInRetry10 = int(cumIn0 * 1.14)
    cumOutRetry10 = int(cumOut0 * 1.12)

    byModel: Dict[str, Any] = {}
    totLow = 0.0
    totHigh = 0.0
    for m in models:
        inPrice, outPrice = MODEL_PRICING_USD_PER_M.get(m, (3.00, 15.00))
        # Arm A (verifierOff) + Arm B (verifierOn)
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
    staleStates: Sequence[Dict[str, Any]],
    arm: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []
    useVerifier = (arm == "verifierOn")
    maxTries = (MAX_RETRIES + 1) if useVerifier else 1

    for idx, (st, act, stale) in enumerate(zip(steps, activeStates, staleStates), 1):
        history.append({"role": "user", "content": stepPrompt(st)})
        attempts: List[Dict[str, Any]] = []
        for k in range(maxTries):
            t0 = time.perf_counter()
            raw, it, ot, stop = call(history)
            llmMs = (time.perf_counter() - t0) * 1000.0
            eq, val = parseTwoLineResponse(raw)
            tg0 = time.perf_counter()
            rep = verify_engineering_answer(eq, verifierVariablesForStep(st, act, val), domain=st.domain)
            gMs = (time.perf_counter() - tg0) * 1000.0
            truth = scoreStepAnswer(st, act, stale, eq, val)
            att = {
                "attempt": k + 1,
                "chatDepthMessages": len(history),
                "rawText": raw,
                "equation": eq,
                "statedValue": val,
                "stopReason": stop,
                "verifierStatus": rep.status,
                "verifierPassed": rep.status in ACCEPTED_STATUSES,
                "verifierErrors": list(rep.detected_errors),
                "truth": truth["verdict"],
                "eqOk": truth["eqOk"],
                "valOk": truth["valOk"],
                "staleInputUsed": truth["staleInputUsed"],
                "trueVal": truth["trueVal"],
                "inputTokens": it,
                "outputTokens": ot,
                "llmMs": round(llmMs, 1),
                "guardMs": round(gMs, 3),
            }
            attempts.append(att)
            history.append({"role": "assistant", "content": raw if raw.strip() else "(no answer)"})
            if not useVerifier or att["verifierPassed"] or k == MAX_RETRIES:
                break
            fb = (
                f"Your previous answer for {st.stepId} failed deterministic verification ({rep.status}):\n"
                f"{rep.llm_feedback}\n"
                f"Fix the equation and/or numeric value using the active design inputs and output ONLY the two lines:\n"
                f"EQUATION: ...\nVALUE: ..."
            )
            history.append({"role": "user", "content": fb})
        records.append({
            "stepIndex": idx, "stepId": st.stepId, "phase": st.phase,
            "postRevision": st.postRevision, "recallBackSteps": st.recallBackSteps,
            "attempts": attempts,
        })
        print(f"  [{arm}] {st.stepId} (msgs={attempts[0]['chatDepthMessages']}): " +
              " -> ".join(f"{a['truth']}/{a['verifierStatus']}" for a in attempts), flush=True)
    return records


def summarizeArm(records: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
    n = len(records)
    firstErrors = 0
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
        "firstErrors": firstErrors,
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
    activeStates = solveReferenceChain(steps, applyRevisions=True)
    staleStates = solveReferenceChain(steps, applyRevisions=False)
    call = makeAnthropicCaller(args.model, temp, args.max_tokens)
    result: Dict[str, Any] = {
        "mode": "longChatStressLiveEvaluation",
        "preRegistration": "benchmarks/longChatStressPreRegistration.md",
        "problemSetSha256": problemSetSha256(),
        "provider": "anthropic",
        "model": args.model,
        "requestSettings": {"temperature": temp, "maxTokens": args.max_tokens, "maxRetries": MAX_RETRIES},
        "scoring": {"relTol": REL_TOL, "randomSets": N_RANDOM_SETS, "seed": SCORE_SEED},
        "orthogPhysguardVersion": opg.__version__,
        "timestampUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arms": {},
    }
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        recs = runContinuousArm(call, steps, activeStates, staleStates, arm)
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
