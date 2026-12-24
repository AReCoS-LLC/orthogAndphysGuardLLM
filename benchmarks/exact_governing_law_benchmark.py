#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Study E: Exact Symbolic Governing-Law Verification Benchmark (40 Zero-Numeric Cases).

Evaluates 40 dimensionally valid, zero-numeric symbolic engineering equations:
  - 10 valid canonical forms, algebraic rearrangements, and unfamiliar aliases
  - 30 dimensionally-consistent symbolic defects (6 per category across
    constant_factor, sign_inversion, missing_term, spurious_term, and
    functional_form_or_exponent)

Compares 4 approaches on identical equations and variable declarations:
  1. Unverified Pass-Through
  2. Dimensional Analysis Alone (7D Rational SI)
  3. Orthog-PhysGuard 4-Stage (syntax + 7D SI + numeric + domain rules, no governing law)
  4. Orthog-PhysGuard 5-Stage (adds Stage 5 exact symbolic governing-law verification)

Usage:
    python benchmarks/exact_governing_law_benchmark.py
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Mapping, Optional

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    OrthogonalStructureStore,
    analyze_expression,
    parse_unit,
    verify_engineering_answer,
)
from orthog_physguard.expr_engine import VariableSpec


@dataclass(frozen=True)
class LawBenchCase:
    case_id: str
    domain: str
    law_id: str
    equation: str
    units: Dict[str, str]
    is_defect: bool
    expected_defect_type: str  # "none" or one of the 5 defect categories
    symbol_map: Optional[Dict[str, str]] = None
    use_cooling_store: bool = False
    description: str = ""


def _build_cooling_store() -> OrthogonalStructureStore:
    store = OrthogonalStructureStore(payload_dim=8, seed=2026)
    store.bind("wall", "heat_transfer_rate", "q_wall", "W")
    store.bind("film", "convective_heat_transfer_coefficient", "alpha_film", "W/(m^2*K)")
    store.bind("plate", "surface_area", "S_plate", "m^2")
    store.bind("hot_surface", "temperature", "theta_s", "K")
    store.bind("ambient_fluid", "temperature", "theta_inf", "K")
    store.build_superposition()
    return store


def build_cases() -> List[LawBenchCase]:
    bernoulli_units = {
        "P_1": "Pa", "P_2": "Pa", "rho": "kg/m^3",
        "v_1": "m/s", "v_2": "m/s", "g": "m/s^2",
        "z_1": "m", "z_2": "m",
    }
    return [
        # --- 10 Valid Rearrangements & Unfamiliar Symbol Aliases ---
        LawBenchCase("GL-V01", "mechanics_structures", "newton_second_law", "F = m * a",
                     {"F": "N", "m": "kg", "a": "m/s^2"}, False, "none", description="Canonical Newton 2nd Law"),
        LawBenchCase("GL-V02", "mechanics_structures", "newton_second_law", "a = F / m",
                     {"F": "N", "m": "kg", "a": "m/s^2"}, False, "none", description="Solved for acceleration"),
        LawBenchCase("GL-V03", "mechanics_structures", "newton_second_law", "m = F / a",
                     {"F": "N", "m": "kg", "a": "m/s^2"}, False, "none", description="Solved for mass"),
        LawBenchCase("GL-V04", "mechanics_structures", "newton_second_law", "F - m * a = 0",
                     {"F": "N", "m": "kg", "a": "m/s^2"}, False, "none", description="Zero-residual form"),
        LawBenchCase("GL-V05", "mechanics_structures", "newton_second_law", "F / (m * a) = 1",
                     {"F": "N", "m": "kg", "a": "m/s^2"}, False, "none", description="Unit-ratio form"),
        LawBenchCase("GL-V06", "mechanics_structures", "kinetic_energy", "2 * KE = m * v^2",
                     {"KE": "J", "m": "kg", "v": "m/s"}, False, "none", description="Cleared fraction kinetic energy"),
        LawBenchCase("GL-V07", "mechanics_structures", "harmonic_frequency", "omega_n^2 = k_stiff / m_mass",
                     {"omega_n": "1/s", "k_stiff": "N/m", "m_mass": "kg"}, False, "none", description="Squared harmonic frequency"),
        LawBenchCase("GL-V08", "fluid_systems", "bernoulli_steady",
                     "P_2 - P_1 + 0.5 * rho * (v_2^2 - v_1^2) + rho * g * (z_2 - z_1) = 0",
                     bernoulli_units, False, "none", description="Rearranged Bernoulli with decimal 0.5"),
        LawBenchCase("GL-V09", "mechanics_structures", "newton_second_law", "F_net = m_body * a_x",
                     {"F_net": "N", "m_body": "kg", "a_x": "m/s^2"}, False, "none",
                     symbol_map={"F_net": "F", "m_body": "m", "a_x": "a"},
                     description="Unfamiliar aliases via explicit symbol_map"),
        LawBenchCase("GL-V10", "thermo_hvac", "newton_cooling",
                     "q_wall = alpha_film * S_plate * (theta_s - theta_inf)",
                     {"q_wall": "W", "alpha_film": "W/(m^2*K)", "S_plate": "m^2", "theta_s": "K", "theta_inf": "K"},
                     False, "none", use_cooling_store=True,
                     description="Unfamiliar aliases via OrthogonalStructureStore"),

        # --- 6 Constant-Factor Defects ---
        LawBenchCase("GL-D01", "mechanics_structures", "kinetic_energy", "KE = m * v^2",
                     {"KE": "J", "m": "kg", "v": "m/s"}, True, "constant_factor", description="Missing 1/2 in KE"),
        LawBenchCase("GL-D02", "mechanics_structures", "cantilever_tip_deflection",
                     "delta_tip = F_tip * L_beam^3 / (E_mod * I_xx)",
                     {"delta_tip": "m", "F_tip": "N", "L_beam": "m", "E_mod": "Pa", "I_xx": "m^4"},
                     True, "constant_factor", description="Missing 1/3 in cantilever deflection"),
        LawBenchCase("GL-D03", "mechanics_structures", "cantilever_tip_deflection",
                     "delta_tip = 0.33 * F_tip * L_beam^3 / (E_mod * I_xx)",
                     {"delta_tip": "m", "F_tip": "N", "L_beam": "m", "E_mod": "Pa", "I_xx": "m^4"},
                     True, "constant_factor", description="Truncated 0.33 != exact 1/3"),
        LawBenchCase("GL-D04", "mechanics_structures", "euler_buckling", "P_cr = E_mod * I_xx / L_eff^2",
                     {"P_cr": "N", "E_mod": "Pa", "I_xx": "m^4", "L_eff": "m"},
                     True, "constant_factor", description="Missing pi^2 in Euler buckling"),
        LawBenchCase("GL-D05", "fluid_systems", "darcy_weisbach", "h_f = f_d * (L_pipe / D_pipe) * (v^2 / g)",
                     {"h_f": "m", "f_d": "1", "L_pipe": "m", "D_pipe": "m", "v": "m/s", "g": "m/s^2"},
                     True, "constant_factor", description="Missing 1/2 in Darcy-Weisbach"),
        LawBenchCase("GL-D06", "thermo_hvac", "cylindrical_conduction",
                     "q_pipe = k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)",
                     {"q_pipe": "W", "k_ins": "W/(m*K)", "L_run": "m", "T_inner": "K", "T_outer": "K", "r_out": "m", "r_in": "m"},
                     True, "constant_factor", description="Missing 2*pi in cylindrical conduction"),

        # --- 6 Sign-Inversion Defects ---
        LawBenchCase("GL-D07", "thermo_hvac", "newton_cooling", "Q_dot = h_conv * A_area * (T1 + T2)",
                     {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
                     True, "sign_inversion", description="Plus instead of minus in Newton cooling"),
        LawBenchCase("GL-D08", "thermo_hvac", "newton_cooling", "Q_dot = h_conv * A_area * (T2 - T1)",
                     {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
                     True, "sign_inversion", description="Reversed T2 - T1"),
        LawBenchCase("GL-D09", "thermo_hvac", "transient_energy_balance", "dE_dt = Q_loss - Q_in",
                     {"dE_dt": "W", "Q_loss": "W", "Q_in": "W"},
                     True, "sign_inversion", description="Reversed storage energy balance"),
        LawBenchCase("GL-D10", "thermo_hvac", "stefan_boltzmann",
                     "Q_dot = eps_rad * sigma_SB * A_area * (T1^4 + T2^4)",
                     {"Q_dot": "W", "eps_rad": "1", "sigma_SB": "W/(m^2*K^4)", "A_area": "m^2", "T1": "K", "T2": "K"},
                     True, "sign_inversion", description="Plus instead of minus in radiation"),
        LawBenchCase("GL-D11", "electrical_circuits", "voltage_divider", "V_out = V_in * R2 / (R1 - R2)",
                     {"V_out": "V", "V_in": "V", "R1": "Ohm", "R2": "Ohm"},
                     True, "sign_inversion", description="Minus instead of plus in divider denominator"),
        LawBenchCase("GL-D12", "fluid_systems", "bernoulli_steady",
                     "P_1 - 0.5 * rho * v_1^2 + rho * g * z_1 = P_2 + 0.5 * rho * v_2^2 + rho * g * z_2",
                     bernoulli_units, True, "sign_inversion", description="Inverted upstream kinetic head sign"),

        # --- 6 Missing-Term Defects ---
        LawBenchCase("GL-D13", "fluid_systems", "bernoulli_steady",
                     "P_1 + rho * g * z_1 = P_2 + rho * g * z_2",
                     {k: v for k, v in bernoulli_units.items() if k not in ("v_1", "v_2")},
                     True, "missing_term", description="Bernoulli missing kinetic head terms"),
        LawBenchCase("GL-D14", "fluid_systems", "bernoulli_steady",
                     "P_1 + 0.5 * rho * v_1^2 = P_2 + 0.5 * rho * v_2^2",
                     {k: v for k, v in bernoulli_units.items() if k not in ("g", "z_1", "z_2")},
                     True, "missing_term", description="Bernoulli missing elevation head terms"),
        LawBenchCase("GL-D15", "thermo_hvac", "transient_energy_balance", "dE_dt = Q_in",
                     {"dE_dt": "W", "Q_in": "W"}, True, "missing_term", description="Energy balance missing -Q_loss"),
        LawBenchCase("GL-D16", "electrical_circuits", "kcl_two_branch", "I_total = I_b1",
                     {"I_total": "A", "I_b1": "A"}, True, "missing_term", description="KCL missing branch I_b2"),
        LawBenchCase("GL-D17", "thermo_hvac", "newton_cooling", "Q_dot = h_conv * A_area * T1",
                     {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K"},
                     True, "missing_term", description="Convection missing ambient -h*A*T2 term"),
        LawBenchCase("GL-D18", "thermo_hvac", "stefan_boltzmann",
                     "Q_dot = eps_rad * sigma_SB * A_area * T1^4",
                     {"Q_dot": "W", "eps_rad": "1", "sigma_SB": "W/(m^2*K^4)", "A_area": "m^2", "T1": "K"},
                     True, "missing_term", description="Radiation missing surroundings -T2^4 term"),

        # --- 6 Spurious-Term Defects ---
        LawBenchCase("GL-D19", "mechanics_structures", "newton_second_law", "F = m * a + F_drag",
                     {"F": "N", "m": "kg", "a": "m/s^2", "F_drag": "N"},
                     True, "spurious_term", description="Spurious drag force on net F=ma"),
        LawBenchCase("GL-D20", "mechanics_structures", "kinetic_energy", "KE = 0.5 * m * v^2 + m * g * h",
                     {"KE": "J", "m": "kg", "v": "m/s", "g": "m/s^2", "h": "m"},
                     True, "spurious_term", description="Spurious potential energy in kinetic energy"),
        LawBenchCase("GL-D21", "electrical_circuits", "ohms_law", "V = I * R + V_offset",
                     {"V": "V", "I": "A", "R": "Ohm", "V_offset": "V"},
                     True, "spurious_term", description="Spurious offset voltage in Ohm's law"),
        LawBenchCase("GL-D22", "thermo_hvac", "newton_cooling", "Q_dot = h_conv * A_area * (T1 - T2) + Q_rad",
                     {"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K", "Q_rad": "W"},
                     True, "spurious_term", description="Spurious radiation term in pure convection"),
        LawBenchCase("GL-D23", "thermo_hvac", "transient_energy_balance", "dE_dt = Q_in - Q_loss + W_shaft",
                     {"dE_dt": "W", "Q_in": "W", "Q_loss": "W", "W_shaft": "W"},
                     True, "spurious_term", description="Spurious shaft work in pure heat balance"),
        LawBenchCase("GL-D24", "fluid_systems", "bernoulli_steady",
                     "P_1 + 0.5 * rho * v_1^2 + rho * g * z_1 + P_loss = P_2 + 0.5 * rho * v_2^2 + rho * g * z_2",
                     {**bernoulli_units, "P_loss": "Pa"},
                     True, "spurious_term", description="Spurious loss term in inviscid Bernoulli"),

        # --- 6 Functional-Form / Exponent Defects ---
        LawBenchCase("GL-D25", "thermo_hvac", "counterflow_lmtd", "Q_dot = U * A_area * (dT1 + dT2) / 2",
                     {"Q_dot": "W", "U": "W/(m^2*K)", "A_area": "m^2", "dT1": "K", "dT2": "K"},
                     True, "functional_form_or_exponent", description="AMTD instead of counterflow LMTD"),
        LawBenchCase("GL-D26", "thermo_hvac", "stefan_boltzmann",
                     "Q_dot = eps_rad * sigma_SB * A_area * (T1 - T2)^4",
                     {"Q_dot": "W", "eps_rad": "1", "sigma_SB": "W/(m^2*K^4)", "A_area": "m^2", "T1": "K", "T2": "K"},
                     True, "functional_form_or_exponent", description="(T1-T2)^4 instead of T1^4-T2^4"),
        LawBenchCase("GL-D27", "thermo_hvac", "cooling_cop", "COP_c = W_comp / Q_evap",
                     {"COP_c": "1", "W_comp": "W", "Q_evap": "W"},
                     True, "functional_form_or_exponent", description="Inverted COP ratio"),
        LawBenchCase("GL-D28", "fluid_systems", "pump_shaft_power",
                     "W_shaft = rho * g * Q_vol * H_pump * eta_pump",
                     {"W_shaft": "W", "rho": "kg/m^3", "g": "m/s^2", "Q_vol": "m^3/s", "H_pump": "m", "eta_pump": "1"},
                     True, "functional_form_or_exponent", description="Multiplied by eta_pump instead of dividing"),
        LawBenchCase("GL-D29", "electrical_circuits", "voltage_divider", "V_out = V_in * R1 / (R1 + R2)",
                     {"V_out": "V", "V_in": "V", "R1": "Ohm", "R2": "Ohm"},
                     True, "functional_form_or_exponent", description="Wrong resistor R1 in divider numerator"),
        LawBenchCase("GL-D30", "fluid_systems", "darcy_weisbach",
                     "h_f = f_d * (D_pipe / L_pipe) * (v^2 / (2 * g))",
                     {"h_f": "m", "f_d": "1", "D_pipe": "m", "L_pipe": "m", "v": "m/s", "g": "m/s^2"},
                     True, "functional_form_or_exponent", description="Inverted D/L instead of L/D"),
    ]


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 4)


def run_benchmark() -> Dict[str, Any]:
    cases = build_cases()
    cooling_store = _build_cooling_store()

    total = len(cases)
    n_defects = sum(1 for c in cases if c.is_defect)
    n_valid = total - n_defects

    methods: Dict[str, Dict[str, Any]] = {
        "unverified_pass_through": {"correct": 0, "missed_defects": 0, "false_rejections": 0, "latencies_ms": []},
        "dimensional_analysis_alone": {"correct": 0, "missed_defects": 0, "false_rejections": 0, "latencies_ms": []},
        "orthog_physguard_4stage": {"correct": 0, "missed_defects": 0, "false_rejections": 0, "latencies_ms": []},
        "orthog_physguard_5stage": {"correct": 0, "missed_defects": 0, "false_rejections": 0, "latencies_ms": []},
    }

    per_category: Dict[str, Dict[str, int]] = {}
    case_records: List[Dict[str, Any]] = []
    exact_defect_type_matches = 0

    # Warm SymPy once so p50/p95 measure steady-state verification latency (not module import)
    _ = verify_engineering_answer(
        "F = m * a", {"F": "N", "m": "kg", "a": "m/s^2"},
        domain="mechanics_structures", governing_law="newton_second_law",
    )

    for c in cases:
        vspecs: Mapping[str, VariableSpec] = {k: VariableSpec(u) for k, u in c.units.items()}
        assumptions: Dict[str, Any] = {"orthogonal_store": cooling_store} if c.use_cooling_store else {}

        # 1. Unverified pass-through (accepts everything)
        m1 = methods["unverified_pass_through"]
        m1["latencies_ms"].append(0.0)
        if c.is_defect:
            m1["missed_defects"] += 1
        else:
            m1["correct"] += 1

        # 2. Dimensional analysis alone (exact 7D rational SI)
        t0 = time.perf_counter()
        da = analyze_expression(c.equation, vspecs)
        dt_da = (time.perf_counter() - t0) * 1000.0
        da_flagged = not (da.dimensional_consistent and da.unit_scale_consistent)
        m2 = methods["dimensional_analysis_alone"]
        m2["latencies_ms"].append(dt_da)
        if c.is_defect:
            if da_flagged:
                m2["correct"] += 1
            else:
                m2["missed_defects"] += 1
        else:
            if da_flagged:
                m2["false_rejections"] += 1
            else:
                m2["correct"] += 1

        # 3. Orthog-PhysGuard 4-Stage (no governing_law, zero numeric values)
        t0 = time.perf_counter()
        r4 = verify_engineering_answer(c.equation, c.units, assumptions=assumptions, domain=c.domain)
        dt_4 = (time.perf_counter() - t0) * 1000.0
        r4_flagged = (r4.status == "ERROR_DETECTED")
        m3 = methods["orthog_physguard_4stage"]
        m3["latencies_ms"].append(dt_4)
        if c.is_defect:
            if r4_flagged:
                m3["correct"] += 1
            else:
                m3["missed_defects"] += 1
        else:
            if r4_flagged:
                m3["false_rejections"] += 1
            else:
                m3["correct"] += 1

        # 4. Orthog-PhysGuard 5-Stage (with Stage 5 exact symbolic governing-law verifier)
        t0 = time.perf_counter()
        r5 = verify_engineering_answer(
            c.equation,
            c.units,
            assumptions=assumptions,
            domain=c.domain,
            governing_law=c.law_id,
            law_symbol_map=c.symbol_map,
        )
        dt_5 = (time.perf_counter() - t0) * 1000.0
        r5_flagged = (r5.status == "ERROR_DETECTED")
        law_stage = r5.checks.get("governing_law")
        law_ok = law_stage is not None and law_stage.status == "passed"
        m4 = methods["orthog_physguard_5stage"]
        m4["latencies_ms"].append(dt_5)

        if c.is_defect:
            cat = per_category.setdefault(c.expected_defect_type, {"total": 0, "detected_4stage": 0, "detected_5stage": 0, "exact_type_5stage": 0})
            cat["total"] += 1
            if r4_flagged:
                cat["detected_4stage"] += 1
            if r5_flagged:
                m4["correct"] += 1
                cat["detected_5stage"] += 1
            else:
                m4["missed_defects"] += 1
        else:
            if r5_flagged or not law_ok:
                m4["false_rejections"] += 1
            else:
                m4["correct"] += 1

        # Direct Stage-5 defect type match verification
        from orthog_physguard.law_verifier import verify_governing_law
        lr = verify_governing_law(c.equation, c.law_id, symbol_map=c.symbol_map, orthogonal_store=cooling_store if c.use_cooling_store else None)
        if c.is_defect and lr.defect_type == c.expected_defect_type:
            exact_defect_type_matches += 1
            per_category[c.expected_defect_type]["exact_type_5stage"] += 1

        case_records.append({
            "case_id": c.case_id,
            "domain": c.domain,
            "law_id": c.law_id,
            "equation": c.equation,
            "is_defect": c.is_defect,
            "expected_defect_type": c.expected_defect_type,
            "dim_analysis_consistent": da.dimensional_consistent,
            "stage4_status": r4.status,
            "stage5_status": r5.status,
            "stage5_law_status": law_stage.status if law_stage else "missing",
            "stage5_defect_type": lr.defect_type,
            "stage5_latency_ms": round(dt_5, 4),
        })

    # Format final summary
    methods_summary: Dict[str, Any] = {}
    for name, st in methods.items():
        lats = st["latencies_ms"]
        methods_summary[name] = {
            "accuracy": round(st["correct"] / total, 4),
            "correct": st["correct"],
            "total": total,
            "missed_defects": st["missed_defects"],
            "defect_recall": round((n_defects - st["missed_defects"]) / n_defects, 4),
            "false_rejections": st["false_rejections"],
            "false_rejection_rate": round(st["false_rejections"] / n_valid, 4),
            "mean_latency_ms": round(statistics.mean(lats), 4),
            "p50_latency_ms": _percentile(lats, 50),
            "p95_latency_ms": _percentile(lats, 95),
        }

    return {
        "benchmark": "Study E — Exact Symbolic Governing-Law Verification (Zero-Numeric)",
        "total_cases": total,
        "valid_rearrangement_cases": n_valid,
        "defect_cases": n_defects,
        "defect_cases_dimensionally_consistent": sum(1 for r in case_records if r["is_defect"] and r["dim_analysis_consistent"]),
        "stage5_exact_defect_type_matches": f"{exact_defect_type_matches}/{n_defects}",
        "methods": methods_summary,
        "per_defect_category": {
            cat: {
                **vals,
                "recall_4stage": round(vals["detected_4stage"] / vals["total"], 4),
                "recall_5stage": round(vals["detected_5stage"] / vals["total"], 4),
                "exact_type_accuracy_5stage": round(vals["exact_type_5stage"] / vals["total"], 4),
            }
            for cat, vals in per_category.items()
        },
        "cases": case_records,
    }


def main() -> None:
    report = run_benchmark()
    out_path = ROOT / "benchmarks" / "results" / "exact_governing_law_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved: {out_path}")
    print(f"Total cases: {report['total_cases']} ({report['valid_rearrangement_cases']} valid, {report['defect_cases']} defects; "
          f"{report['defect_cases_dimensionally_consistent']}/{report['defect_cases']} defects pass 7D SI dimensions)")
    print(f"Stage 5 exact defect-type matches: {report['stage5_exact_defect_type_matches']}")
    print("")
    print(f"{'Method':<30} {'Acc':>7} {'Missed':>7} {'FalseRej':>9} {'p50(ms)':>9} {'p95(ms)':>9}")
    print("-" * 76)
    for name, m in report["methods"].items():
        print(
            f"{name:<30} {m['accuracy']*100:>6.1f}% {m['missed_defects']:>7d} "
            f"{m['false_rejections']:>9d} {m['p50_latency_ms']:>9.2f} {m['p95_latency_ms']:>9.2f}"
        )


if __name__ == "__main__":
    main()
