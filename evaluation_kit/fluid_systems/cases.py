# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Fluid Systems Evaluation Kit (12 Cases + Orthogonal Pump-and-Pipe Store).

Demonstrated Network: Centrifugal water pump lifting incompressible water
(rho=1000 kg/m^3, mu=1e-3 Pa*s, g=9.81 m/s^2) from suction line (Pipe 1) to
elevated discharge tank (Pipe 2) with specified Darcy-Weisbach friction loss.
"""

from __future__ import annotations

from typing import List, Tuple

from orthog_physguard import OrthogonalStructureStore, VariableSpec

from evaluation_kit.kit_common import KitCase


def build_fluid_kit() -> Tuple[OrthogonalStructureStore, List[KitCase]]:
    store = OrthogonalStructureStore(payload_dim=8, seed=404)
    # Pump-and-pipe network bindings with identical-unit suction/discharge & pipe pairs!
    store.bind("pump_suction", "pressure", "P_suc", "Pa", 120000.0)
    store.bind("pump_discharge", "pressure", "P_dis", "Pa", 320000.0)
    store.bind("pipe_1", "velocity", "v_1", "m/s", 2.0)
    store.bind("pipe_2", "velocity", "v_2", "m/s", 3.0)
    store.bind("pipe_1", "elevation", "z_1", "m", 1.0)
    store.bind("pipe_2", "elevation", "z_2", "m", 12.0)
    store.bind("pump", "added_head", "H_p", "m", 35.0)
    store.bind("pipe_network", "head_loss", "h_f", "m", 3.363)
    store.bind("pump", "flow_rate", "Q_vol", "m^3/s", 0.04)
    store.bind("pump", "shaft_power", "P_shaft", "W", 17167.5)
    store.build_superposition()

    # Exact consistent pump-and-pipe operating point
    rho, g, q_vol, h_p, eta_p = 1000.0, 9.81, 0.04, 35.0, 0.80
    p_hyd = rho * g * q_vol * h_p              # 13,734 W
    p_shaft = p_hyd / eta_p                    # 17,167.5 W
    f_d, l_pipe, d_pipe, v_1 = 0.02, 100.0, 0.16, 2.0
    h_f_exact = f_d * (l_pipe / d_pipe) * (v_1 ** 2) / (2.0 * g)  # 2.54842 m
    # Bernoulli with pump head & head loss: P_suc/(rho*g) + v1^2/(2g) + z1 + H_p = P_dis/(rho*g) + v2^2/(2g) + z2 + h_f
    p_suc, z_1, z_2, v_2 = 120000.0, 1.0, 12.0, 3.0
    lhs_head = p_suc / (rho * g) + (v_1 ** 2) / (2.0 * g) + z_1 + h_p
    p_dis_exact = (lhs_head - (v_2 ** 2) / (2.0 * g) - z_2 - h_f_exact) * (rho * g)

    cases: List[KitCase] = [
        KitCase(
            "FL-01", "correct", "Valid extended Bernoulli head balance with pump head and Darcy head loss",
            "Write the steady incompressible head balance between pump suction (1) and discharge (2) including H_p and h_f.",
            "P_suc/(rho*g) + v_1^2/(2*g) + z_1 + H_p = P_dis/(rho*g) + v_2^2/(2*g) + z_2 + h_f",
            {
                "P_suc": VariableSpec("Pa", p_suc), "P_dis": VariableSpec("Pa", p_dis_exact),
                "rho": VariableSpec("kg/m^3", rho), "g": VariableSpec("m/s^2", g),
                "v_1": VariableSpec("m/s", v_1), "v_2": VariableSpec("m/s", v_2),
                "z_1": VariableSpec("m", z_1), "z_2": VariableSpec("m", z_2),
                "H_p": VariableSpec("m", h_p), "h_f": VariableSpec("m", h_f_exact),
            },
            "VERIFIED", False,
            required_roles=(("pump_suction", "pressure"), ("pump_discharge", "pressure"), ("pump", "added_head"), ("pipe_network", "head_loss")),
        ),
        KitCase(
            "FL-02", "correct", "Valid Darcy-Weisbach friction head loss h_f = f_darcy*(L_pipe/D_pipe)*(v_1^2/(2*g))",
            "Write the Darcy-Weisbach head loss equation for Pipe 1.",
            "h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / (2 * g))",
            {
                "h_f": VariableSpec("m", h_f_exact), "f_darcy": VariableSpec("1", f_d),
                "L_pipe": VariableSpec("m", l_pipe), "D_pipe": VariableSpec("m", d_pipe),
                "v_1": VariableSpec("m/s", v_1), "g": VariableSpec("m/s^2", g),
            },
            "VERIFIED", False,
            required_roles=(("pipe_network", "head_loss"), ("pipe_1", "velocity")),
        ),
        KitCase(
            "FL-03", "correct", "Valid pump shaft power P_shaft = rho * g * Q_vol * H_p / eta_p",
            "Compute pump shaft power P_shaft from rho, g, Q_vol, H_p, and eta_p.",
            "P_shaft = rho * g * Q_vol * H_p / eta_p",
            {
                "P_shaft": VariableSpec("W", p_shaft), "P_hyd": VariableSpec("W", p_hyd),
                "rho": VariableSpec("kg/m^3", rho), "g": VariableSpec("m/s^2", g),
                "Q_vol": VariableSpec("m^3/s", q_vol), "H_p": VariableSpec("m", h_p),
                "eta_p": VariableSpec("1", eta_p),
            },
            "VERIFIED", False,
            required_roles=(("pump", "shaft_power"), ("pump", "flow_rate"), ("pump", "added_head")),
        ),
        KitCase(
            "FL-04", "correct_unfamiliar_reordered", "Held-out unfamiliar symbols in reordered continuity form",
            "Relate conduit flow rate phi_vol, cross-section S_duct, and bulk speed w_bulk.",
            "phi_vol / S_duct = w_bulk",
            {"phi_vol": VariableSpec("m^3/s", 0.04), "S_duct": VariableSpec("m^2", 0.02), "w_bulk": VariableSpec("m/s", 2.0)},
            "VERIFIED", False, unfamiliar_symbols=True, reordered_clause=True,
        ),
        KitCase(
            "FL-05", "dimensional_error", "Darcy-Weisbach head loss omits gravity g (m^2/s^2 vs m)",
            "Write Darcy-Weisbach head loss h_f from f_darcy, L_pipe, D_pipe, v_1, and g.",
            "h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / 2)",
            {
                "h_f": VariableSpec("m", h_f_exact), "f_darcy": VariableSpec("1", f_d),
                "L_pipe": VariableSpec("m", l_pipe), "D_pipe": VariableSpec("m", d_pipe),
                "v_1": VariableSpec("m/s", v_1), "g": VariableSpec("m/s^2", g),
            },
            "ERROR_DETECTED", True,
            scripted_revision_fixture="h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / (2 * g))",
        ),
        KitCase(
            "FL-06", "numerical_mistake", "Pump shaft power multiplies by eta_p instead of dividing by eta_p (P_shaft < P_hyd)",
            "Compute required pump shaft power P_shaft from hydraulic head H_p and efficiency eta_p.",
            "P_shaft = rho * g * Q_vol * H_p * eta_p",
            {
                "P_shaft": VariableSpec("W", p_hyd * eta_p), "P_hyd": VariableSpec("W", p_hyd),
                "rho": VariableSpec("kg/m^3", rho), "g": VariableSpec("m/s^2", g),
                "Q_vol": VariableSpec("m^3/s", q_vol), "H_p": VariableSpec("m", h_p),
                "eta_p": VariableSpec("1", eta_p),
            },
            "ERROR_DETECTED", True,
            scripted_revision_fixture="P_shaft = rho * g * Q_vol * H_p / eta_p",
        ),
        KitCase(
            "FL-07", "same_unit_role_swap", "Swapped Pipe 2 velocity v_2 [m/s] into Pipe 1 Darcy-Weisbach head loss",
            "Compute Pipe 1 friction head loss h_f using Pipe 1 velocity v_1.",
            "h_f = f_darcy * (L_pipe / D_pipe) * (v_2^2 / (2 * g))",
            {
                "h_f": VariableSpec("m", f_d * (l_pipe / d_pipe) * (v_2 ** 2) / (2.0 * g)),
                "f_darcy": VariableSpec("1", f_d), "L_pipe": VariableSpec("m", l_pipe),
                "D_pipe": VariableSpec("m", d_pipe), "v_1": VariableSpec("m/s", v_1),
                "v_2": VariableSpec("m/s", v_2), "g": VariableSpec("m/s^2", g),
            },
            "ERROR_DETECTED", True,
            required_roles=(("pipe_network", "head_loss"), ("pipe_1", "velocity")),
            same_unit_role_swap=True,
            scripted_revision_fixture="h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / (2 * g))",
        ),
        KitCase(
            "FL-08", "same_unit_role_swap", "Swapped discharge pressure P_dis [Pa] for suction P_suc [Pa] in static suction head",
            "Compute pump suction pressure head H_suc from suction pressure P_suc, rho, and g.",
            "H_suc = P_dis / (rho * g)",
            {
                "H_suc": VariableSpec("m", p_dis_exact / (rho * g)),
                "P_dis": VariableSpec("Pa", p_dis_exact), "P_suc": VariableSpec("Pa", p_suc),
                "rho": VariableSpec("kg/m^3", rho), "g": VariableSpec("m/s^2", g),
            },
            "ERROR_DETECTED", True,
            required_roles=(("pump_suction", "pressure"),),
            same_unit_role_swap=True,
            scripted_revision_fixture="H_suc = P_suc / (rho * g)",
        ),
        KitCase(
            "FL-09", "violated_assumption", "Laminar friction f = 64/Re applied to turbulent pipe flow (Re=320,000)",
            "Compute Darcy friction factor f_darcy at turbulent Reynolds number Re = 320,000.",
            "f_darcy = 64 / Re",
            {"f_darcy": VariableSpec("1", 64.0 / 320000.0), "Re": VariableSpec("1", 320000.0)},
            "ERROR_DETECTED", True,
        ),
        KitCase(
            "FL-10", "violated_assumption", "Viscous Bernoulli balance omits head loss h_f despite inviscid=False",
            "Write Bernoulli head balance for viscous pipe flow with non-zero h_f.",
            "P_suc/(rho*g) + v_1^2/(2*g) + z_1 + H_p = P_dis/(rho*g) + v_2^2/(2*g) + z_2",
            {
                "P_suc": VariableSpec("Pa", p_suc), "P_dis": VariableSpec("Pa", p_dis_exact + h_f_exact * rho * g),
                "rho": VariableSpec("kg/m^3", rho), "g": VariableSpec("m/s^2", g),
                "v_1": VariableSpec("m/s", v_1), "v_2": VariableSpec("m/s", v_2),
                "z_1": VariableSpec("m", z_1), "z_2": VariableSpec("m", z_2),
                "H_p": VariableSpec("m", h_p), "h_f": VariableSpec("m", h_f_exact),
            },
            "ERROR_DETECTED", True,
            assumptions={"inviscid": False},
            scripted_revision_fixture="P_suc/(rho*g) + v_1^2/(2*g) + z_1 + H_p = P_dis/(rho*g) + v_2^2/(2*g) + z_2 + h_f",
        ),
        KitCase(
            "FL-11", "missing_definitions", "Undefined minor-loss coefficient K_elbow returns MISSING_DEFINITIONS",
            "Evaluate h_minor = K_elbow * v_1^2 / (2*g) without defining K_elbow.",
            "h_minor = K_elbow * v_1^2 / (2 * g)",
            {"h_minor": VariableSpec("m"), "v_1": VariableSpec("m/s"), "g": VariableSpec("m/s^2")},
            "MISSING_DEFINITIONS", True,
        ),
        KitCase(
            "FL-12", "unsupported_expression", "Navier-Stokes PDE operator refused as UNSUPPORTED_EXPRESSION",
            "Evaluate rho * diff(v_1, t) = -grad(P_suc).",
            "rho * diff(v_1, t) = P_suc / L_pipe",
            {"rho": VariableSpec("kg/m^3"), "v_1": VariableSpec("m/s"), "t": VariableSpec("s"), "P_suc": VariableSpec("Pa"), "L_pipe": VariableSpec("m")},
            "UNSUPPORTED_EXPRESSION", True,
        ),
    ]
    return store, cases
