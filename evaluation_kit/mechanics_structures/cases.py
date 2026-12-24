# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Mechanics & Structures Evaluation Kit (12 Cases + Orthogonal Assembly Store).

Demonstrated Assembly: Cantilevered steel beam + pinned bracket + bolted flange
with component-specific forces [N], moments [N*m], stresses [Pa], safety factor,
and elastic/kinetic energy relationships.
"""

from __future__ import annotations

from typing import List, Tuple

from orthog_physguard import OrthogonalStructureStore, VariableSpec

from evaluation_kit.kit_common import KitCase


def build_mechanics_kit() -> Tuple[OrthogonalStructureStore, List[KitCase]]:
    store = OrthogonalStructureStore(payload_dim=8, seed=202)
    # Assembly bindings — deliberately includes IDENTICAL-UNIT variables on distinct components!
    store.bind("cantilever_beam", "tip_force", "F_tip", "N", 4000.0)
    store.bind("bolted_flange", "clamp_force", "F_bolt", "N", 12000.0)
    store.bind("cantilever_beam", "root_moment", "M_wall", "N*m", 8000.0)
    store.bind("pinned_bracket", "local_moment", "M_bracket", "N*m", 1500.0)
    store.bind("cantilever_beam", "bending_stress", "sigma_b", "Pa", 80e6)
    store.bind("bolted_flange", "axial_stress", "sigma_bolt", "Pa", 60e6)
    store.bind("cantilever_beam", "length", "L_beam", "m", 2.0)
    store.bind("cantilever_beam", "inertia", "I_xx", "m^4", 5e-6)
    store.bind("cantilever_beam", "outer_fiber", "c_dist", "m", 0.05)
    store.build_superposition()

    cases: List[KitCase] = [
        KitCase(
            "ME-01", "correct", "Valid cantilever root moment equilibrium M_wall = F_tip * L_beam",
            "Compute cantilever wall reaction moment M_wall from F_tip and L_beam.",
            "M_wall = F_tip * L_beam",
            {"M_wall": VariableSpec("N*m", 8000.0), "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0)},
            "VERIFIED", False,
            required_roles=(("cantilever_beam", "root_moment"), ("cantilever_beam", "tip_force"), ("cantilever_beam", "length")),
        ),
        KitCase(
            "ME-02", "correct", "Valid Euler-Bernoulli bending stress within steel yield limit (SF=2)",
            "Compute maximum bending stress sigma_b from M_wall, c_dist, and I_xx with yield limit sigma_y and SF.",
            "sigma_b = M_wall * c_dist / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 80e6), "M_wall": VariableSpec("N*m", 8000.0),
                "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
                "sigma_y": VariableSpec("Pa", 250e6), "SF": VariableSpec("1", 2.0),
            },
            "VERIFIED", False,
            required_roles=(("cantilever_beam", "bending_stress"), ("cantilever_beam", "root_moment"), ("cantilever_beam", "outer_fiber"), ("cantilever_beam", "inertia")),
        ),
        KitCase(
            "ME-03", "correct", "Valid bolted-flange axial stress with kN/mm^2 -> MPa unit consistency",
            "Compute bolt axial stress sigma_bolt from F_bolt and A_bolt.",
            "sigma_bolt = F_bolt / A_bolt",
            {"sigma_bolt": VariableSpec("Pa", 60e6), "F_bolt": VariableSpec("N", 12000.0), "A_bolt": VariableSpec("m^2", 2e-4)},
            "VERIFIED", False,
            required_roles=(("bolted_flange", "axial_stress"), ("bolted_flange", "clamp_force")),
        ),
        KitCase(
            "ME-04", "correct_unfamiliar_reordered", "Held-out unfamiliar symbols in reordered kinetic energy form",
            "Relate moving carriage energy E_kin, mass m_sled, and speed u_sled.",
            "2 * E_kin / m_sled = u_sled^2",
            {"E_kin": VariableSpec("J", 450.0), "m_sled": VariableSpec("kg", 25.0), "u_sled": VariableSpec("m/s", 6.0)},
            "VERIFIED", False, unfamiliar_symbols=True, reordered_clause=True,
        ),
        KitCase(
            "ME-05", "dimensional_error", "Bending stress omits neutral-axis distance c_dist (N/m^3 vs Pa)",
            "Compute bending stress sigma_b from M_wall, c_dist, and I_xx.",
            "sigma_b = M_wall / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 80e6), "M_wall": VariableSpec("N*m", 8000.0),
                "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
            },
            "ERROR_DETECTED", True,
            scripted_revision_fixture="sigma_b = M_wall * c_dist / I_xx",
        ),
        KitCase(
            "ME-06", "dimensional_error", "Kinetic energy drops exponent on velocity (v instead of v^2)",
            "Write kinetic energy KE from m_block and v_block.",
            "KE = 0.5 * m_block * v_block",
            {"KE": VariableSpec("J", 180.0), "m_block": VariableSpec("kg", 10.0), "v_block": VariableSpec("m/s", 6.0)},
            "ERROR_DETECTED", True,
            scripted_revision_fixture="KE = 0.5 * m_block * v_block^2",
        ),
        KitCase(
            "ME-07", "numerical_mistake", "Strain energy omits 0.5 factor (U_el = k_spring * x_def^2)",
            "Write linear elastic spring strain energy U_el from k_spring and x_def.",
            "U_el = k_spring * x_def^2",
            {"U_el": VariableSpec("J", 25.0), "k_spring": VariableSpec("N/m", 20000.0), "x_def": VariableSpec("m", 0.05)},
            "ERROR_DETECTED", True,
            scripted_revision_fixture="U_el = 0.5 * k_spring * x_def^2",
        ),
        KitCase(
            "ME-08", "same_unit_role_swap", "Swapped bolted-flange F_bolt [N] for cantilever F_tip [N] in root moment",
            "Compute cantilever root moment M_wall using cantilever tip force F_tip and L_beam.",
            "M_wall = F_bolt * L_beam",
            {
                "M_wall": VariableSpec("N*m", 24000.0), "F_bolt": VariableSpec("N", 12000.0),
                "F_tip": VariableSpec("N", 4000.0), "L_beam": VariableSpec("m", 2.0),
            },
            "ERROR_DETECTED", True,
            required_roles=(("cantilever_beam", "root_moment"), ("cantilever_beam", "tip_force"), ("cantilever_beam", "length")),
            same_unit_role_swap=True,
            scripted_revision_fixture="M_wall = F_tip * L_beam",
        ),
        KitCase(
            "ME-09", "same_unit_role_swap", "Swapped pinned-bracket M_bracket [N*m] for cantilever M_wall [N*m]",
            "Compute cantilever root bending stress sigma_b from M_wall, c_dist, and I_xx.",
            "sigma_b = M_bracket * c_dist / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 15e6), "M_bracket": VariableSpec("N*m", 1500.0),
                "M_wall": VariableSpec("N*m", 8000.0), "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
            },
            "ERROR_DETECTED", True,
            required_roles=(("cantilever_beam", "bending_stress"), ("cantilever_beam", "root_moment"), ("cantilever_beam", "outer_fiber"), ("cantilever_beam", "inertia")),
            same_unit_role_swap=True,
            scripted_revision_fixture="sigma_b = M_wall * c_dist / I_xx",
        ),
        KitCase(
            "ME-10", "violated_assumption", "Linear elastic bending formula applied under elastic_regime=False (plastic)",
            "Evaluate linear elastic bending stress when the material has yielded (elastic_regime=False).",
            "sigma_b = M_wall * c_dist / I_xx",
            {
                "sigma_b": VariableSpec("Pa", 80e6), "M_wall": VariableSpec("N*m", 8000.0),
                "c_dist": VariableSpec("m", 0.05), "I_xx": VariableSpec("m^4", 5e-6),
            },
            "ERROR_DETECTED", True,
            assumptions={"elastic_regime": False},
        ),
        KitCase(
            "ME-11", "missing_definitions", "Undefined stress concentration factor K_t returns MISSING_DEFINITIONS",
            "Evaluate sigma_b = K_t * M_wall * c_dist / I_xx without defining K_t.",
            "sigma_b = K_t * M_wall * c_dist / I_xx",
            {"sigma_b": VariableSpec("Pa"), "M_wall": VariableSpec("N*m"), "c_dist": VariableSpec("m"), "I_xx": VariableSpec("m^4")},
            "MISSING_DEFINITIONS", True,
            scripted_revision_fixture="sigma_b = M_wall * c_dist / I_xx",
        ),
        KitCase(
            "ME-12", "unsupported_expression", "Differential beam-deflection ODE refused as UNSUPPORTED_EXPRESSION",
            "Evaluate E_mod * I_xx * diff(w_def, x, 4) = q_load.",
            "E_mod * I_xx * diff(w_def, x) = M_wall",
            {"E_mod": VariableSpec("Pa"), "I_xx": VariableSpec("m^4"), "w_def": VariableSpec("m"), "x": VariableSpec("m"), "M_wall": VariableSpec("N*m")},
            "UNSUPPORTED_EXPRESSION", True,
        ),
    ]
    return store, cases
