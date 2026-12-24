# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Electrical Circuits Evaluation Kit (12 Cases + Orthogonal Node/Branch Store).

Demonstrated Network: 12 V DC source feeding series resistor R1 = 100 Ohm into
Node A, which splits into two parallel branches:
  - Branch 1: R2 = 300 Ohm -> I_b1 = 0.02 A (20 mA), V_nodeA = 6.0 V
  - Branch 2: R3 = 150 Ohm -> I_b2 = 0.04 A (40 mA), V_nodeA = 6.0 V
  - Total source current: I_src = I_b1 + I_b2 = 0.06 A (60 mA)
  - Series drop: V_R1 = 6.0 V, KVL: V_src = V_R1 + V_nodeA = 12.0 V
  - Power: P_src = 0.72 W = P_R1 (0.36 W) + P_R2 (0.12 W) + P_R3 (0.24 W)
"""

from __future__ import annotations

from typing import List, Tuple

from orthog_physguard import OrthogonalStructureStore, VariableSpec

from evaluation_kit.kit_common import KitCase


def build_electrical_kit() -> Tuple[OrthogonalStructureStore, List[KitCase]]:
    store = OrthogonalStructureStore(payload_dim=8, seed=303)
    # Multi-node / multi-branch DC network with identical-unit variables across branches!
    store.bind("source", "voltage", "V_src", "V", 12.0)
    store.bind("node_A", "voltage", "V_nodeA", "V", 6.0)
    store.bind("resistor_R1", "voltage_drop", "V_R1", "V", 6.0)
    store.bind("source", "current", "I_src", "A", 0.06)
    store.bind("branch_1", "current", "I_b1", "A", 0.02)
    store.bind("branch_2", "current", "I_b2", "A", 0.04)
    store.bind("branch_1", "resistance", "R_2", "Ohm", 300.0)
    store.bind("branch_2", "resistance", "R_3", "Ohm", 150.0)
    store.bind("branch_1", "power", "P_R2", "W", 0.12)
    store.bind("branch_2", "power", "P_R3", "W", 0.24)
    store.build_superposition()

    cases: List[KitCase] = [
        KitCase(
            "EL-01", "correct", "Valid KCL balance at Node A (I_src = I_b1 + I_b2)",
            "Write Kirchhoff's Current Law at Node A relating I_src, I_b1, and I_b2.",
            "I_src = I_b1 + I_b2",
            {"I_src": VariableSpec("A", 0.06), "I_b1": VariableSpec("A", 0.02), "I_b2": VariableSpec("A", 0.04)},
            "VERIFIED", False,
            required_roles=(("source", "current"), ("branch_1", "current"), ("branch_2", "current")),
        ),
        KitCase(
            "EL-02", "correct", "Valid KVL loop balance (V_src = V_R1 + V_nodeA)",
            "Write Kirchhoff's Voltage Law around the source and R1 loop.",
            "V_src = V_R1 + V_nodeA",
            {"V_src": VariableSpec("V", 12.0), "V_R1": VariableSpec("V", 6.0), "V_nodeA": VariableSpec("V", 6.0)},
            "VERIFIED", False,
            required_roles=(("source", "voltage"), ("resistor_R1", "voltage_drop"), ("node_A", "voltage")),
        ),
        KitCase(
            "EL-03", "correct", "Valid Joule power with matched SI scales (P_R2 = I_b1^2 * R_2)",
            "Compute power dissipated in Branch 1 resistor R_2 from I_b1 and R_2.",
            "P_R2 = I_b1^2 * R_2",
            {"P_R2": VariableSpec("W", 0.12), "I_b1": VariableSpec("A", 0.02), "R_2": VariableSpec("Ohm", 300.0)},
            "VERIFIED", False,
            required_roles=(("branch_1", "power"), ("branch_1", "current"), ("branch_1", "resistance")),
        ),
        KitCase(
            "EL-04", "correct_unfamiliar_reordered", "Held-out unfamiliar symbols in reordered Ohm's law (u_bus / r_shunt = j_arm)",
            "Relate bus voltage u_bus, shunt resistance r_shunt, and arm current j_arm.",
            "u_bus / r_shunt = j_arm",
            {"u_bus": VariableSpec("V", 24.0), "r_shunt": VariableSpec("Ohm", 400.0), "j_arm": VariableSpec("A", 0.06)},
            "VERIFIED", False, unfamiliar_symbols=True, reordered_clause=True,
        ),
        KitCase(
            "EL-05", "dimensional_error", "Power equation drops square on current (P_R2 = I_b1 * R_2 gives V, not W)",
            "Compute power P_R2 dissipated in resistor R_2 from current I_b1 and resistance R_2.",
            "P_R2 = I_b1 * R_2",
            {"P_R2": VariableSpec("W", 0.12), "I_b1": VariableSpec("A", 0.02), "R_2": VariableSpec("Ohm", 300.0)},
            "ERROR_DETECTED", True,
            scripted_revision_fixture="P_R2 = I_b1^2 * R_2",
        ),
        KitCase(
            "EL-06", "unit_scale_error", "Unit-scale mismatch: V [V] = I [mA] * R [Ohm] without 1e-3 factor",
            "Compute resistor voltage drop V_nodeA [V] from current I_b1 [mA] and resistance R_2 [Ohm].",
            "V_nodeA = I_b1 * R_2",
            {"V_nodeA": VariableSpec("V", 6.0), "I_b1": VariableSpec("mA", 20.0), "R_2": VariableSpec("Ohm", 300.0)},
            "ERROR_DETECTED", True,
        ),
        KitCase(
            "EL-07", "numerical_mistake", "KVL numerical violation (V_src = 12 V vs V_R1 + V_nodeA = 14 V)",
            "Verify KVL balance V_src = V_R1 + V_nodeA.",
            "V_src = V_R1 + V_nodeA",
            {"V_src": VariableSpec("V", 12.0), "V_R1": VariableSpec("V", 8.0), "V_nodeA": VariableSpec("V", 6.0)},
            "ERROR_DETECTED", True,
        ),
        KitCase(
            "EL-08", "same_unit_role_swap", "Swapped Branch 2 current I_b2 [A] into Branch 1 power P_R2 [W]",
            "Compute Branch 1 resistor power P_R2 using Branch 1 current I_b1 and resistance R_2.",
            "P_R2 = I_b2^2 * R_2",
            {
                "P_R2": VariableSpec("W", 0.48), "I_b2": VariableSpec("A", 0.04),
                "I_b1": VariableSpec("A", 0.02), "R_2": VariableSpec("Ohm", 300.0),
            },
            "ERROR_DETECTED", True,
            required_roles=(("branch_1", "power"), ("branch_1", "current"), ("branch_1", "resistance")),
            same_unit_role_swap=True,
            scripted_revision_fixture="P_R2 = I_b1^2 * R_2",
        ),
        KitCase(
            "EL-09", "same_unit_role_swap", "Swapped source V_src [V] for Node A voltage V_nodeA [V] on Branch 2",
            "Compute Branch 2 current I_b2 from Node A voltage V_nodeA and resistance R_3.",
            "I_b2 = V_src / R_3",
            {
                "I_b2": VariableSpec("A", 0.08), "V_src": VariableSpec("V", 12.0),
                "V_nodeA": VariableSpec("V", 6.0), "R_3": VariableSpec("Ohm", 150.0),
            },
            "ERROR_DETECTED", True,
            required_roles=(("branch_2", "current"), ("node_A", "voltage"), ("branch_2", "resistance")),
            same_unit_role_swap=True,
            scripted_revision_fixture="I_b2 = V_nodeA / R_3",
        ),
        KitCase(
            "EL-10", "violated_assumption", "Linear Ohm's law applied under nonlinear diode assumption (linear_dc=False)",
            "Apply V_nodeA = I_b1 * R_2 to a nonlinear semiconductor branch (linear_dc=False).",
            "V_nodeA = I_b1 * R_2",
            {"V_nodeA": VariableSpec("V", 6.0), "I_b1": VariableSpec("A", 0.02), "R_2": VariableSpec("Ohm", 300.0)},
            "ERROR_DETECTED", True,
            assumptions={"linear_dc": False},
        ),
        KitCase(
            "EL-11", "missing_definitions", "Undefined thermal derating factor k_temp returns MISSING_DEFINITIONS",
            "Evaluate P_R2 = k_temp * I_b1^2 * R_2 without defining k_temp.",
            "P_R2 = k_temp * I_b1^2 * R_2",
            {"P_R2": VariableSpec("W"), "I_b1": VariableSpec("A"), "R_2": VariableSpec("Ohm")},
            "MISSING_DEFINITIONS", True,
            scripted_revision_fixture="P_R2 = I_b1^2 * R_2",
        ),
        KitCase(
            "EL-12", "unsupported_expression", "Time-domain inductor differential equation refused as UNSUPPORTED_EXPRESSION",
            "Evaluate V_L = L_ind * diff(I_L, t).",
            "V_L = L_ind * diff(I_L, t)",
            {"V_L": VariableSpec("V"), "L_ind": VariableSpec("Ohm*s"), "I_L": VariableSpec("A"), "t": VariableSpec("s")},
            "UNSUPPORTED_EXPRESSION", True,
        ),
    ]
    return store, cases
