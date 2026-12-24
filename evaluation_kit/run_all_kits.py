#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Consolidated Multi-Domain Evaluation Kit Runner.

Runs all four reference domain kits backed by the SAME Orthog-PhysGuard
orthogonal Clifford Cl(N,0) core and 7D rational SI verification engine:
  1. HVAC-R & Heat Transfer (`thermo_hvac`)
  2. Mechanics & Structures (`mechanics_structures`)
  3. Electrical Circuits (`electrical_circuits`)
  4. Fluid Systems (`fluid_systems`)

Produces per-kit `reference_results.json` files and a consolidated report
(`evaluation_kit/consolidated_report.json`) with per-domain accuracy, missed
errors, false rejections, unresolved cases, same-unit role-swap catches,
orthogonal recovery error / interference, verifier latency, and peak memory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from evaluation_kit.electrical_circuits.cases import build_electrical_kit
from evaluation_kit.fluid_systems.cases import build_fluid_kit
from evaluation_kit.hvac_r.cases import build_hvac_kit
from evaluation_kit.kit_common import collect_software_manifest, evaluate_domain_kit, print_kit_summary
from evaluation_kit.mechanics_structures.cases import build_mechanics_kit


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all 4 Orthog-PhysGuard Domain Evaluation Kits")
    ap.add_argument("--live-llm", action="store_true", help="Also run optional live-LLM workflow (no reference answers given)")
    ap.add_argument("--model", type=str, default=None, help="Live LLM model name (when --live-llm is set)")
    ap.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (when --live-llm is set)")
    ap.add_argument(
        "--save",
        type=str,
        default=str(Path(__file__).resolve().parent / "consolidated_report.json"),
    )
    args = ap.parse_args()

    kits = [
        ("hvac_r", "thermo_hvac", "HVAC-R & Heat Transfer", build_hvac_kit),
        ("mechanics_structures", "mechanics_structures", "Mechanics & Structures", build_mechanics_kit),
        ("electrical_circuits", "electrical_circuits", "Electrical Circuits", build_electrical_kit),
        ("fluid_systems", "fluid_systems", "Fluid Systems", build_fluid_kit),
    ]

    per_domain: Dict[str, Any] = {}
    totals = {
        "n_cases": 0,
        "exact_status_match": 0,
        "missed_errors": 0,
        "false_rejections": 0,
        "scripted_fixture_corrected": 0,
        "unresolved_cases": 0,
        "same_unit_role_swaps_total": 0,
        "same_unit_role_swaps_caught": 0,
        "same_unit_swaps_missed_by_dim_check_alone": 0,
    }
    all_ok = True

    for kit_id, domain, title, builder in kits:
        store, cases = builder()
        kit_dir = Path(__file__).resolve().parent / kit_id
        rep = evaluate_domain_kit(
            kit_id=kit_id,
            domain=domain,
            title=title,
            store=store,
            cases=cases,
            save_path=kit_dir / "reference_results.json",
            live_llm=args.live_llm,
            llm_model=args.model,
            llm_base_url=args.base_url,
        )
        print_kit_summary(rep)
        s = rep["summary"]
        oc = rep["orthogonal_core_demonstration"]["matched_payload_comparison"]
        per_domain[kit_id] = {
            "domain": domain,
            "title": title,
            "reference_results_path": f"evaluation_kit/{kit_id}/reference_results.json",
            "summary": s,
            "orthogonal_recovery": {
                "k_bindings": oc["k_bindings"],
                "clifford_max_l2_error": oc["clifford_cl_n0"]["max_l2_error"],
                "clifford_storage_bytes": oc["clifford_cl_n0"]["storage_bytes_with_indices"],
                "hrr_matched_payload_l2": oc["hrr_matched_payload"]["mean_l2_error"],
                "map_matched_payload_l2": oc["map_vsa_matched_payload"]["mean_l2_error"],
            },
            "live_llm_status": rep["live_llm_evaluation"].get("status", "not_requested"),
        }
        for k in totals:
            totals[k] += int(s[k])
        if s["missed_errors"] > 0 or s["false_rejections"] > 0 or s["exact_status_match"] != s["n_cases"]:
            all_ok = False

    totals["overall_accuracy_pct"] = round(
        totals["exact_status_match"] / totals["n_cases"] * 100.0, 2
    ) if totals["n_cases"] else 0.0

    consolidated = {
        "title": "Orthog-PhysGuard Multi-Domain Evaluation Kit Consolidated Report",
        "evaluation_mode": "deterministic_verification_and_scripted_fixtures_no_live_llm",
        "live_llm_requested": bool(args.live_llm),
        "software_manifest": collect_software_manifest(),
        "totals": totals,
        "domains": per_domain,
    }
    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    print("=" * 102)
    print("CONSOLIDATED MULTI-DOMAIN REPORT (Shared Orthogonal Core + 7D Rational SI Engine)")
    print("=" * 102)
    print(f"{'Domain Kit':<24} | {'Acc':>9} | {'Missed':>6} | {'FalseR':>6} | {'Unres':>5} | {'RoleSwaps':>9} | {'Cl(N,0) Err':>11} | {'Verif ms':>8} | {'Mem KB':>7}")
    print("-" * 102)
    for kit_id, d in per_domain.items():
        s = d["summary"]
        oc = d["orthogonal_recovery"]
        print(
            f"{kit_id:<24} | {s['exact_status_match']:>2}/{s['n_cases']:<2} {s['accuracy_pct']:>4.0f}% | "
            f"{s['missed_errors']:>6} | {s['false_rejections']:>6} | {s['unresolved_cases']:>5} | "
            f"{s['same_unit_role_swaps_caught']:>4}/{s['same_unit_role_swaps_total']:<4} | "
            f"{oc['clifford_max_l2_error']:>11.2e} | {s['mean_verifier_latency_ms']:>8.3f} | {s['peak_python_memory_kb']:>7.1f}"
        )
    print("-" * 102)
    print(
        f"TOTALS: {totals['exact_status_match']}/{totals['n_cases']} ({totals['overall_accuracy_pct']}%) | "
        f"missed={totals['missed_errors']}, false_rej={totals['false_rejections']}, unresolved={totals['unresolved_cases']} | "
        f"same-unit swaps caught={totals['same_unit_role_swaps_caught']}/{totals['same_unit_role_swaps_total']} "
        f"(dim-only missed {totals['same_unit_swaps_missed_by_dim_check_alone']}/{totals['same_unit_role_swaps_total']})"
    )
    print(f"Saved consolidated report: {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
