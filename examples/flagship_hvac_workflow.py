#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Flagship HVAC-R & Heat-Transfer Workflow Demonstration.

Demonstrates all three buyer-relevant scenarios end-to-end:
  1. Error caught -> specific feedback -> LLM revises -> PhysGuard rechecks & verifies
     (Heat-transfer convection missing area A_area: W vs W/m^2)
  2. Correct calculation accepted with full 4-stage verification & CoolProp R410A check
  3. Unverifiable / Unresolved problem surfaced honestly (arbitrary 1.7x multiplier & Carnot violation)

Run:
    python examples/flagship_hvac_workflow.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    EngineeringContext,
    EngineeringVerificationLoop,
    EquipmentContext,
    HAS_COOLPROP,
    StatePointSpec,
    VariableSpec,
    verify_engineering_answer,
)


def main() -> int:
    print("=== Scenario 1: Error Caught -> Revised -> Rechecked (Heat Transfer) ===")
    vars_ht = {
        "Q_dot": VariableSpec("W", value=5000.0, description="Convective heat transfer rate"),
        "h_conv": VariableSpec("W/(m^2*K)", value=50.0, description="Convective heat transfer coefficient"),
        "A_area": VariableSpec("m^2", value=2.0, description="Heat transfer surface area"),
        "T1": VariableSpec("K", value=350.0, description="Wall surface temperature"),
        "T2": VariableSpec("K", value=300.0, description="Bulk fluid temperature"),
    }

    def demo_llm(prompt: str, attempt: int, prev_report) -> str:
        if attempt == 1:
            return "Q_dot = h_conv * (T1 - T2)"  # common LLM omission of surface area
        return "Q_dot = h_conv * A_area * (T1 - T2)"

    loop = EngineeringVerificationLoop(demo_llm, domain="thermo_hvac", max_retries=2)
    res = loop.run("Compute steady convective heat transfer rate Q_dot.", vars_ht)
    for rec in res.history:
        print(f"Attempt {rec.attempt}: `{rec.proposed_equation}` -> {rec.report.status}")
        if rec.report.detected_errors:
            print(f"  PhysGuard feedback: {rec.report.detected_errors[0]}")
    print("\nReviewable Markdown Report (Final Attempt):\n")
    print(res.final_report.to_markdown())

    print("\n=== Scenario 2: Correct Calculation Accepted (R410A Compressor + CoolProp) ===")
    if HAS_COOLPROP:
        from CoolProp.CoolProp import PropsSI

        p_suc, t_suc, p_dis = 900e3, 285.0, 2600e3
        h_suc = float(PropsSI("H", "P", p_suc, "T", t_suc, "R410A"))
        s_suc = float(PropsSI("S", "P", p_suc, "T", t_suc, "R410A"))
        h_dis_s = float(PropsSI("H", "P", p_dis, "S", s_suc, "R410A"))
        h_dis = h_suc + (h_dis_s - h_suc) / 0.75
        ctx = EngineeringContext(
            equipment=EquipmentContext(equipment_type="compressor", refrigerant="R410A"),
            state_points={"suction": StatePointSpec("suction", "R410A", P=p_suc, T=t_suc, reported_h=h_suc)},
        )
        rep_ok = verify_engineering_answer(
            "W_comp = m_dot * (h_dis - h_suc)",
            {
                "W_comp": VariableSpec("W", value=0.05 * (h_dis - h_suc)),
                "m_dot": VariableSpec("kg/s", value=0.05),
                "h_suc": VariableSpec("J/kg", value=h_suc),
                "h_dis": VariableSpec("J/kg", value=h_dis),
                "P_suc": VariableSpec("Pa", value=p_suc),
                "T_suc": VariableSpec("K", value=t_suc),
                "P_dis": VariableSpec("Pa", value=p_dis),
                "eta_is": VariableSpec("1", value=0.75),
            },
            context=ctx,
        )
        print(rep_ok.to_markdown())
    else:
        print("CoolProp not installed; install with `pip install CoolProp` to enable refrigerant verification.")

    print("\n=== Scenario 3: Dimensionally Consistent but Physically UNVERIFIED ===")
    rep_unv = verify_engineering_answer(
        "Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
        {
            "Q_dot": VariableSpec("W", value=8500.0),
            "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
            "A_area": VariableSpec("m^2", value=2.0),
            "T1": VariableSpec("K", value=350.0),
            "T2": VariableSpec("K", value=300.0),
        },
    )
    print(rep_unv.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
