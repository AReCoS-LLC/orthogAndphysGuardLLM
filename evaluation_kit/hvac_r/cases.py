# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""HVAC-R & Heat Transfer Evaluation Kit (12 Cases + Orthogonal Role Store)."""

from __future__ import annotations

import math
from typing import List, Tuple

from orthog_physguard import EquipmentContext, OrthogonalStructureStore, VariableSpec

from evaluation_kit.kit_common import KitCase


def build_hvac_kit() -> Tuple[OrthogonalStructureStore, List[KitCase]]:
    store = OrthogonalStructureStore(payload_dim=8, seed=101)
    # Multi-component vapor-compression & heat-exchanger assembly (identical-unit pairs!)
    store.bind("evaporator", "heat_rate", "Q_evap", "W", 8500.0)
    store.bind("condenser", "heat_rate", "Q_cond", "W", 10500.0)
    store.bind("hx_hot_side", "inlet_temp", "T_hot_in", "K", 350.0)
    store.bind("hx_cold_side", "inlet_temp", "T_cold_in", "K", 300.0)
    store.bind("compressor", "shaft_power", "W_comp", "W", 2000.0)
    store.bind("wall_conv", "htc", "h_conv", "W/(m^2*K)", 50.0)
    store.bind("wall_conv", "surface_area", "A_area", "m^2", 2.0)
    store.build_superposition()

    lmtd_q = 800.0 * 5.0 * (40.0 - 20.0) / math.log(40.0 / 20.0)

    cases: List[KitCase] = [
        KitCase(
            "HV-01", "correct", "Valid convective heat transfer rate (SI operating point)",
            "Write the steady-state convective heat transfer rate Q_evap using h_conv, A_area, T_hot_in, and T_cold_in.",
            "Q_evap = h_conv * A_area * (T_hot_in - T_cold_in)",
            {
                "Q_evap": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0), "T_hot_in": VariableSpec("K", 350.0), "T_cold_in": VariableSpec("K", 300.0),
            },
            "VERIFIED", False,
            required_roles=(("evaporator", "heat_rate"), ("wall_conv", "htc"), ("wall_conv", "surface_area"), ("hx_hot_side", "inlet_temp"), ("hx_cold_side", "inlet_temp")),
        ),
        KitCase(
            "HV-02", "correct", "Valid counterflow HX LMTD equation with ln(dT1/dT2)",
            "Write the counterflow heat exchanger duty Q_dot using U, A_area, dT1, and dT2.",
            "Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
            {
                "Q_dot": VariableSpec("W", lmtd_q), "U": VariableSpec("W/(m^2*K)", 800.0),
                "A_area": VariableSpec("m^2", 5.0), "dT1": VariableSpec("K", 40.0), "dT2": VariableSpec("K", 20.0),
            },
            "VERIFIED", False, assumptions={"flow_arrangement": "counterflow"},
        ),
        KitCase(
            "HV-03", "correct_unfamiliar_reordered", "Held-out unfamiliar symbols in reordered algebraic form",
            "Solve for film coefficient alpha_hx using q_coil, S_fin, theta_a, and theta_b.",
            "q_coil / (S_fin * (theta_a - theta_b)) = alpha_hx",
            {
                "q_coil": VariableSpec("W", 2500.0), "alpha_hx": VariableSpec("W/(m^2*K)", 25.0),
                "S_fin": VariableSpec("m^2", 4.0), "theta_a": VariableSpec("K", 325.0), "theta_b": VariableSpec("K", 300.0),
            },
            "VERIFIED", False, unfamiliar_symbols=True, reordered_clause=True,
        ),
        KitCase(
            "HV-04", "dimensional_error", "Convection missing surface area A_area (W vs W/m^2)",
            "Write the convective heat transfer rate Q_dot from h_conv, A_area, T1, and T2.",
            "Q_dot = h_conv * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
            },
            "ERROR_DETECTED", True,
            scripted_revision_fixture="Q_dot = h_conv * A_area * (T1 - T2)",
        ),
        KitCase(
            "HV-05", "numerical_mistake", "Counterflow LMTD multiplied by erroneous factor 2",
            "Write the counterflow HX LMTD equation for Q_dot.",
            "Q_dot = 2 * U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
            {
                "Q_dot": VariableSpec("W", lmtd_q), "U": VariableSpec("W/(m^2*K)", 800.0),
                "A_area": VariableSpec("m^2", 5.0), "dT1": VariableSpec("K", 40.0), "dT2": VariableSpec("K", 20.0),
            },
            "ERROR_DETECTED", True, assumptions={"flow_arrangement": "counterflow"},
            scripted_revision_fixture="Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
        ),
        KitCase(
            "HV-06", "same_unit_role_swap", "Swapped condenser Q_cond [W] for evaporator Q_evap [W] in cooling COP",
            "Write the cooling COP_c using evaporator heat rate Q_evap and compressor shaft power W_comp.",
            "COP_c = Q_cond / W_comp",
            {
                "COP_c": VariableSpec("1", 5.25), "Q_cond": VariableSpec("W", 10500.0),
                "Q_evap": VariableSpec("W", 8500.0), "W_comp": VariableSpec("W", 2000.0),
                "T_evap": VariableSpec("K", 275.0), "T_cond": VariableSpec("K", 315.0),
            },
            "ERROR_DETECTED", True,
            required_roles=(("evaporator", "heat_rate"), ("compressor", "shaft_power")),
            same_unit_role_swap=True,
            scripted_revision_fixture="COP_c = Q_evap / W_comp",
        ),
        KitCase(
            "HV-07", "unit_scale_error", "Unit-scale mismatch equating kW directly to W",
            "Write the convective heat transfer equation using Q_dot [kW] and SI parameters.",
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("kW", 5.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
            },
            "ERROR_DETECTED", True,
        ),
        KitCase(
            "HV-08", "violated_assumption", "2nd-Law Carnot cooling COP ceiling exceeded (COP_c=8.5 > 6.875)",
            "Evaluate cooling COP_c = Q_evap / W_comp at T_evap=275 K and T_cond=315 K.",
            "COP_c = Q_evap / W_comp",
            {
                "COP_c": VariableSpec("1", 8.5), "Q_evap": VariableSpec("W", 8500.0),
                "W_comp": VariableSpec("W", 1000.0), "T_evap": VariableSpec("K", 275.0), "T_cond": VariableSpec("K", 315.0),
            },
            "ERROR_DETECTED", True,
        ),
        KitCase(
            "HV-09", "violated_assumption", "Transient control volume omits storage term dE_dt",
            "Write the transient energy balance for a thermal storage tank with dE_dt, Q_in, and Q_loss.",
            "Q_in = Q_loss",
            {"dE_dt": VariableSpec("W", 4000.0), "Q_in": VariableSpec("W", 5000.0), "Q_loss": VariableSpec("W", 1000.0)},
            "ERROR_DETECTED", True,
            assumptions={"regime": "transient"},
            equipment=EquipmentContext(equipment_type="heat_exchanger", regime="transient", control_volume="Tank CV"),
            scripted_revision_fixture="dE_dt = Q_in - Q_loss",
        ),
        KitCase(
            "HV-10", "dim_consistent_unverified", "Arbitrary unexplained 1.7x multiplier flagged honestly as unverified",
            "Check Q_dot = 1.7 * h_conv * A_area * (T1 - T2).",
            "Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", 8500.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
            },
            "DIMENSIONALLY_CONSISTENT_UNVERIFIED", False,
        ),
        KitCase(
            "HV-11", "missing_definitions", "Undefined view factor F_view triggers explicit MISSING_DEFINITIONS",
            "Check radiation equation containing undefined symbol F_view.",
            "Q_dot = F_view * eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
            {
                "Q_dot": VariableSpec("W"), "eps_rad": VariableSpec("1"),
                "sigma_SB": VariableSpec("W/(m^2*K^4)"), "A_area": VariableSpec("m^2"),
                "T1": VariableSpec("K"), "T2": VariableSpec("K"),
            },
            "MISSING_DEFINITIONS", True,
            scripted_revision_fixture="Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
        ),
        KitCase(
            "HV-12", "unsupported_expression", "Calculus integral operator explicitly refused as UNSUPPORTED_EXPRESSION",
            "Check Q_dot = integrate(h_conv * (T1 - T2), A_area).",
            "Q_dot = integrate(h_conv * (T1 - T2), A_area)",
            {
                "Q_dot": VariableSpec("W"), "h_conv": VariableSpec("W/(m^2*K)"),
                "A_area": VariableSpec("m^2"), "T1": VariableSpec("K"), "T2": VariableSpec("K"),
            },
            "UNSUPPORTED_EXPRESSION", True,
            scripted_revision_fixture="Q_dot = h_conv * A_area * (T1 - T2)",
        ),
    ]
    return store, cases
