#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""One-Command Benchmark Reproduction & Artifact Integrity Runner (Orthog-PhysGuard v0.2.3).

Reproduces every published benchmark suite, 4-domain evaluation kit, blind-protocol
self-test, and pre-publish gate in one deterministic command and cross-checks
key metrics against the committed JSON artifacts.

Usage:
    # 1. Fast integrity check of all committed benchmark JSONs & lockfile (< 2s)
    python reproduce_benchmarks.py --verify-only

    # 2. Reproduce all deterministic suites & gates (skips ONNX/neural retraining)
    python reproduce_benchmarks.py --fast

    # 3. Full end-to-end reproduction of ALL published suites (incl. ONNX & neural ablation)
    python reproduce_benchmarks.py --full
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg

COMMITTED_ARTIFACTS: Tuple[str, ...] = (
    "evaluation_kit/consolidated_report.json",
    "benchmarks/results/hvac_comprehensive_benchmark.json",
    "benchmarks/results/algebraic_capacity_and_binding.json",
    "benchmarks/results/llm_internal_structure_ablation.json",
    "benchmarks/results/independent_cross_domain_and_baseline.json",
    "benchmarks/results/exact_governing_law_benchmark.json",
    "benchmarks/results/unseen_240_benchmark.json",
    "benchmarks/results/production_load_benchmark.json",
)


def _installed_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "orthog_physguard": opg.__version__,
    }
    for pkg in ("numpy", "sympy", "CoolProp", "torch", "onnxruntime", "tokenizers", "huggingface-hub"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def verify_committed_artifacts() -> Dict[str, Any]:
    """Verify every committed benchmark JSON artifact exists and matches published invariants."""
    errors: List[str] = []
    summary: Dict[str, Any] = {}

    if not (ROOT / "requirements-benchmarks.lock.txt").is_file():
        errors.append("Missing requirements-benchmarks.lock.txt")

    for rel in COMMITTED_ARTIFACTS:
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"Missing committed benchmark artifact: {rel}")

    if not errors:
        cons = json.loads((ROOT / "evaluation_kit/consolidated_report.json").read_text(encoding="utf-8"))
        tot = cons["totals"]
        summary["domain_kits_48"] = {
            "exact": f"{tot['exact_status_match']}/{tot['n_cases']}",
            "missed_errors": tot["missed_errors"],
            "false_rejections": tot["false_rejections"],
            "same_unit_swaps_caught": f"{tot['same_unit_role_swaps_caught']}/{tot['same_unit_role_swaps_total']}",
            "evaluation_type": "synthetic_deterministic_fixtures",
        }
        if tot["missed_errors"] != 0 or tot["false_rejections"] != 0:
            errors.append(f"4-domain kits non-zero errors: {tot}")

        u240 = json.loads((ROOT / "benchmarks/results/unseen_240_benchmark.json").read_text(encoding="utf-8"))
        m6 = u240["methods"]["6_orthog_physguard_complete"]
        m5 = u240["methods"]["5_conventional_ast_dict_plus_all_rules"]
        m3 = u240["methods"]["3_sympy_cas_baseline"]
        summary["unseen_240"] = {
            "orthog_complete": m6["exact_matches"],
            "routine_p50_ms": round(m6["p50_latency_ms"], 2),
            "mean_with_stage5_ms": round(m6["mean_latency_ms"], 2),
            "dict_ast_same_rules": m5["exact_matches"],
            "dict_ast_p50_ms": round(m5["p50_latency_ms"], 2),
            "sympy_cas": m3["exact_matches"],
            "sympy_p50_ms": round(m3["p50_latency_ms"], 2),
            "evaluation_type": "synthetic_procedural_unseen_fixtures",
        }
        if m6["missed_errors"] != 0 or m6["false_rejections"] != 0:
            errors.append(f"N=240 non-zero errors: {m6}")

        ind64 = json.loads((ROOT / "benchmarks/results/independent_cross_domain_and_baseline.json").read_text(encoding="utf-8"))
        sa = ind64["study_a_64_unseen_5_way_baseline_comparison"]
        pg64 = sa["methods"]["5_orthog_physguard_v022"]
        sp64 = sa["methods"]["3_sympy_cas_baseline"]
        summary["independent_64"] = {
            "orthog": pg64["exact_status_matches"],
            "orthog_p50_ms": round(pg64["p50_latency_ms"], 2),
            "orthog_mean_ms": round(pg64["mean_latency_ms"], 2),
            "sympy_cas": sp64["exact_status_matches"],
            "sympy_p50_ms": round(sp64["p50_latency_ms"], 2),
            "sympy_mean_ms": round(sp64["mean_latency_ms"], 2),
            "mean_speedup_vs_sympy_x": sa["orthog_speedup_vs_sympy_x"],
            "fuzz_500_crashes": ind64["study_c_500_eq_adversarial_fuzz_and_latency"]["unhandled_exceptions"],
            "fuzz_500_peak_ram_kb": ind64["study_c_500_eq_adversarial_fuzz_and_latency"]["peak_memory_kb"],
        }

        s5 = json.loads((ROOT / "benchmarks/results/exact_governing_law_benchmark.json").read_text(encoding="utf-8"))
        s5_m = s5["methods"]["orthog_physguard_5stage"]
        summary["stage5_symbolic_laws_40"] = {
            "exact": f"{s5_m['correct']}/{s5_m['total']}",
            "p50_ms": round(s5_m["p50_latency_ms"], 1),
            "p95_ms": round(s5_m["p95_latency_ms"], 1),
            "note": "Opt-in SymPy symbolic equivalence (reported separately from routine Stages 1-4 p50 1.07-1.81 ms).",
        }

        bind = json.loads((ROOT / "benchmarks/results/algebraic_capacity_and_binding.json").read_text(encoding="utf-8"))
        k64 = [r for r in bind["capacity_and_binding_comparison"] if r["K_bindings"] == 64][0]
        summary["algebraic_binding_k64"] = {
            "clifford_l2": k64["clifford_cl_n0"]["max_l2_err"],
            "hrr_l2": round(k64["hrr_identical_payload"]["mean_l2_err"], 4),
            "map_vsa_l2": round(k64["map_vsa_identical_payload"]["mean_l2_err"], 4),
        }

        prod = json.loads((ROOT / "benchmarks/results/production_load_benchmark.json").read_text(encoding="utf-8"))
        summary["production_load_and_concurrency"] = {
            "ruleset_version": prod["ruleset_version"],
            "routine_p50_ms": prod["routine_stages_1_to_4_sdk"]["p50_ms"],
            "routine_p95_ms": prod["routine_stages_1_to_4_sdk"]["p95_ms"],
            "stage5_p50_ms": prod["stage5_symbolic_laws_opt_in"]["p50_ms"],
            "stage5_p95_ms": prod["stage5_symbolic_laws_opt_in"]["p95_ms"],
            "http_c16_req_per_s": prod["concurrent_http_rest_api"][-1]["throughput_req_per_s"],
            "http_c16_errors": prod["concurrent_http_rest_api"][-1]["errors"],
            "routine_peak_tracemalloc_kb": prod["cpu_ram_footprint"]["routine_peak_tracemalloc_kb"],
            "all_bounded_guards_passed": prod["bounded_execution_guards"]["all_guards_passed"],
        }
        if not prod["bounded_execution_guards"]["all_guards_passed"]:
            errors.append("production_load_benchmark bounded_execution_guards failed.")

    return {
        "mode": "verify_only",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": _installed_versions(),
        "passed": len(errors) == 0,
        "errors": errors,
        "published_metrics": summary,
    }


def run_reproduction(mode: str) -> Dict[str, Any]:
    """Execute benchmark scripts according to mode ('fast' or 'full') and validate integrity."""
    steps: List[Tuple[str, List[str]]] = [
        ("4_domain_kits_48", [sys.executable, str(ROOT / "evaluation_kit/run_all_kits.py")]),
        ("algebraic_binding", [sys.executable, str(ROOT / "benchmarks/algebraic_capacity_and_binding_benchmark.py")]),
        ("stage5_laws_40", [sys.executable, str(ROOT / "benchmarks/exact_governing_law_benchmark.py")]),
        ("unseen_240", [sys.executable, str(ROOT / "benchmarks/unseen_240_benchmark.py")]),
        ("live_llm_40_schema_self_test", [sys.executable, str(ROOT / "benchmarks/live_frontier_llm_benchmark.py"), "--self-test"]),
        ("blind_external_protocol_self_test", [sys.executable, str(ROOT / "benchmarks/blind_external_eval_harness.py"), "--self-test"]),
        ("production_load_concurrency", [sys.executable, str(ROOT / "benchmarks/production_load_benchmark.py")]),
    ]
    if mode == "full":
        steps.extend([
            ("hvac_24_and_onnx", [sys.executable, str(ROOT / "benchmarks/hvac_comprehensive_benchmark.py")]),
            ("independent_64_chains_fuzz_onnx", [sys.executable, str(ROOT / "benchmarks/independent_cross_domain_and_baseline_benchmark.py")]),
            ("neural_ablation_verifier_off", [sys.executable, str(ROOT / "benchmarks/llm_internal_structure_ablation.py")]),
        ])
    else:
        steps.extend([
            ("hvac_24_no_onnx", [sys.executable, str(ROOT / "benchmarks/hvac_comprehensive_benchmark.py"), "--skip-onnx"]),
            ("independent_64_no_onnx", [sys.executable, str(ROOT / "benchmarks/independent_cross_domain_and_baseline_benchmark.py"), "--skip-onnx"]),
        ])
    steps.append(("pre_publish_gate_p1_p5", [sys.executable, str(ROOT / "checks/publish_gate.py")]))

    step_results: List[Dict[str, Any]] = []
    all_ok = True
    t_start = time.perf_counter()

    for name, cmd in steps:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt_s = round(time.perf_counter() - t0, 2)
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        step_results.append({
            "step": name,
            "command": " ".join(cmd),
            "passed": ok,
            "returncode": proc.returncode,
            "duration_s": dt_s,
            "stderr_tail": proc.stderr.strip()[-400:] if not ok else "",
        })
        print(f"[{'PASS' if ok else 'FAIL'}] {name} ({dt_s:.2f}s)")
        if not ok:
            print(proc.stderr[-600:] or proc.stdout[-600:])

    post_check = verify_committed_artifacts()
    return {
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": _installed_versions(),
        "total_duration_s": round(time.perf_counter() - t_start, 2),
        "passed": all_ok and post_check["passed"],
        "steps": step_results,
        "artifact_verification": post_check,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="One-command reproduction of all Orthog-PhysGuard published benchmarks")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--verify-only", action="store_true", help="Verify committed benchmark JSON artifacts & lockfile without re-running suites")
    grp.add_argument("--fast", action="store_true", help="Re-run all deterministic verification suites & gates (skips ONNX & neural training)")
    grp.add_argument("--full", action="store_true", help="Re-run ALL published suites including ONNX decoding and neural ablations")
    parser.add_argument("--out", default=None, help="Optional JSON file path to save the reproduction manifest")
    args = parser.parse_args(argv)

    if args.verify_only:
        report = verify_committed_artifacts()
    elif args.fast:
        report = run_reproduction("fast")
    else:
        report = run_reproduction("full")

    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
