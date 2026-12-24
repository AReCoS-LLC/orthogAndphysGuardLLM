# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Shared schema and runner for all Orthog-PhysGuard domain evaluation kits.

Clearly distinguishes:
  - Deterministic verification & scripted-feedback fixtures (no live LLM inference)
  - Optional live LLM workflow (--live-llm) that receives ONLY the engineering prompt
    and variable definitions (NEVER the benchmark's expected/reference answer),
    attempts generation, receives verifier feedback, and attempts revision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    EngineeringVerificationLoop,
    EquipmentContext,
    OrthogonalStructureStore,
    StatePointSpec,
    VariableSpec,
    make_openai_compatible_adapter,
    verify_engineering_answer,
)


@dataclass(frozen=True)
class KitCase:
    case_id: str
    category: str
    description: str
    task_prompt: str
    proposed_equation: str
    variables: Mapping[str, VariableSpec]
    expected_status: str
    is_defective_or_blocked: bool
    assumptions: Mapping[str, Any] = field(default_factory=dict)
    required_roles: Tuple[Tuple[str, str], ...] = ()
    unfamiliar_symbols: bool = False
    reordered_clause: bool = False
    same_unit_role_swap: bool = False
    scripted_revision_fixture: Optional[str] = None
    equipment: Optional[EquipmentContext] = None
    state_points: Mapping[str, StatePointSpec] = field(default_factory=dict)


def collect_software_manifest() -> Dict[str, str]:
    info = {
        "orthog_physguard": opg.__version__,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
    }
    for pkg in ("numpy", "torch", "CoolProp", "sympy"):
        try:
            mod = __import__(pkg)
            info[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            info[pkg] = "not installed"
    return info


def evaluate_domain_kit(
    *,
    kit_id: str,
    domain: str,
    title: str,
    store: OrthogonalStructureStore,
    cases: Sequence[KitCase],
    save_path: Optional[Path] = None,
    live_llm: bool = False,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_api_key_env: str = "OPENAI_API_KEY",
) -> Dict[str, Any]:
    """Run orthogonal binding evaluation + 4-stage deterministic verification (+ optional live LLM)."""
    # 1. Orthogonal Core Demonstration: bind, recover, and measure matched-payload interference
    recovery_rows = store.query_all()
    interference = store.compare_matched_payload_interference(seed=2026)

    # 2. Deterministic Verification & Scripted-Feedback Fixtures (strictly labeled — no live LLM!)
    tracemalloc.start()
    lats: List[float] = []
    exact_matches = 0
    missed_errors = 0
    false_rejections = 0
    unresolved_cases = 0
    scripted_corrected = 0
    same_unit_swaps_total = 0
    same_unit_swaps_caught = 0
    dim_only_missed_swaps = 0
    case_reports: List[Dict[str, Any]] = []

    for c in cases:
        assump = dict(c.assumptions)
        if c.required_roles:
            assump["orthogonal_store"] = store
            assump["required_roles"] = c.required_roles

        t0 = time.perf_counter()
        rep = verify_engineering_answer(
            c.proposed_equation,
            c.variables,
            assumptions=assump,
            domain=domain,
            equipment=c.equipment,
            state_points=c.state_points or None,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lats.append(dt_ms)

        is_exact = rep.status == c.expected_status
        if is_exact:
            exact_matches += 1
        if c.is_defective_or_blocked and rep.passed:
            missed_errors += 1
        if (not c.is_defective_or_blocked) and (not rep.passed):
            false_rejections += 1

        if c.same_unit_role_swap:
            same_unit_swaps_total += 1
            if not rep.passed:
                same_unit_swaps_caught += 1
            # Prove dimensional check alone misses this swap
            if rep.dimensional_consistent and rep.unit_scale_consistent:
                dim_only_missed_swaps += 1

        # Deterministic scripted-feedback loop test (explicitly labeled as fixture, not live LLM)
        scripted_loop_status = None
        if c.is_defective_or_blocked:
            def _fixture_fn(prompt: str, attempt: int, prev: Any, _c: KitCase = c) -> str:
                if attempt == 1 or _c.scripted_revision_fixture is None:
                    return _c.proposed_equation
                return _c.scripted_revision_fixture

            lres = EngineeringVerificationLoop(_fixture_fn, domain=domain, max_retries=1).run(
                c.task_prompt,
                c.variables,
                assumptions=assump,
                equipment=c.equipment,
                state_points=c.state_points or None,
            )
            scripted_loop_status = lres.final_status
            if lres.corrected:
                scripted_corrected += 1
            elif lres.final_status == "UNRESOLVED":
                unresolved_cases += 1

        case_reports.append({
            "case_id": c.case_id,
            "category": c.category,
            "description": c.description,
            "unfamiliar_symbols": c.unfamiliar_symbols,
            "reordered_clause": c.reordered_clause,
            "same_unit_role_swap": c.same_unit_role_swap,
            "expected_status": c.expected_status,
            "got_status": rep.status,
            "exact_match": is_exact,
            "dimensional_consistent": rep.dimensional_consistent,
            "stages": {k: v.status for k, v in rep.checks.items()},
            "scripted_fixture_loop_status": scripted_loop_status,
            "verifier_latency_ms": round(dt_ms, 4),
            "detected_errors": rep.detected_errors[:3],
        })

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 3. Optional Real-LLM Workflow (zero benchmark reference answer leakage!)
    live_llm_report: Dict[str, Any] = {"enabled": False, "status": "not_requested"}
    if live_llm:
        api_key = os.environ.get(llm_api_key_env, "").strip()
        if not api_key:
            live_llm_report = {
                "enabled": True,
                "status": "skipped_missing_api_key",
                "reason": f"Environment variable {llm_api_key_env} is not set. No synthetic results fabricated.",
            }
        else:
            model_name = llm_model or os.environ.get("OPG_LLM_MODEL", "gpt-4o-mini")
            base_url = llm_base_url or os.environ.get("OPG_LLM_BASE_URL", "https://api.openai.com/v1")
            adapter = make_openai_compatible_adapter(
                model=model_name,
                base_url=base_url,
                api_key=api_key,
                temperature=0.0,
            )
            live_rows = []
            live_verified = 0
            live_corrected = 0
            live_unresolved = 0
            # Run on non-unsupported cases where an algebraic answer exists, NEVER passing expected/reference equations!
            eval_cases = [c for c in cases if c.expected_status not in ("UNSUPPORTED_EXPRESSION", "MISSING_DEFINITIONS")][:5]
            for c in eval_cases:
                assump = dict(c.assumptions)
                if c.required_roles:
                    assump["orthogonal_store"] = store
                    assump["required_roles"] = c.required_roles
                var_desc = ", ".join(f"{k} [{v.unit}]" + (f" = {v.value}" if v.value is not None else "") for k, v in c.variables.items())
                clean_prompt = (
                    f"Engineering task ({domain}): {c.task_prompt}\n"
                    f"Defined variables: {var_desc}\n"
                    f"Return ONLY one algebraic equation using the defined variable symbols."
                )
                lres = EngineeringVerificationLoop(adapter, domain=domain, max_retries=2, timeout_s=45.0).run(
                    clean_prompt,
                    c.variables,
                    assumptions=assump,
                    equipment=c.equipment,
                    state_points=c.state_points or None,
                )
                if lres.final_status in ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED"):
                    live_verified += 1
                if lres.corrected:
                    live_corrected += 1
                if lres.final_status == "UNRESOLVED":
                    live_unresolved += 1
                live_rows.append({
                    "case_id": c.case_id,
                    "initial_status": lres.initial_status,
                    "final_status": lres.final_status,
                    "corrected": lres.corrected,
                    "attempts_used": lres.attempts_used,
                    "final_equation": lres.final_equation,
                    "total_llm_latency_ms": round(lres.total_llm_latency_ms, 2),
                    "total_verifier_latency_ms": round(lres.total_verifier_latency_ms, 4),
                })
            live_llm_report = {
                "enabled": True,
                "status": "completed",
                "model": model_name,
                "reference_answer_provided_to_llm": False,
                "n_cases_evaluated": len(eval_cases),
                "verified_or_consistent": live_verified,
                "corrected_after_feedback": live_corrected,
                "unresolved": live_unresolved,
                "cases": live_rows,
            }

    n_total = len(cases)
    n_defective = sum(1 for c in cases if c.is_defective_or_blocked)
    payload: Dict[str, Any] = {
        "kit_id": kit_id,
        "domain": domain,
        "title": title,
        "evaluation_mode": "deterministic_verification_and_scripted_fixtures_no_live_llm",
        "software_manifest": collect_software_manifest(),
        "orthogonal_core_demonstration": {
            "bindings": [
                {
                    "component": r.component,
                    "role": r.role,
                    "expected_symbol": r.expected_symbol,
                    "recovered_symbol": r.recovered_symbol,
                    "unit": r.unit,
                    "exact_match": r.exact_symbol_match,
                    "l2_error": r.l2_error,
                    "max_crosstalk_interference": r.max_crosstalk_interference,
                }
                for r in recovery_rows
            ],
            "matched_payload_comparison": interference,
        },
        "summary": {
            "n_cases": n_total,
            "n_defective_or_blocked": n_defective,
            "exact_status_match": exact_matches,
            "accuracy_pct": round(exact_matches / n_total * 100.0, 2) if n_total else 0.0,
            "missed_errors": missed_errors,
            "false_rejections": false_rejections,
            "scripted_fixture_corrected": scripted_corrected,
            "unresolved_cases": unresolved_cases,
            "same_unit_role_swaps_total": same_unit_swaps_total,
            "same_unit_role_swaps_caught": same_unit_swaps_caught,
            "same_unit_swaps_missed_by_dim_check_alone": dim_only_missed_swaps,
            "mean_verifier_latency_ms": round(statistics.mean(lats), 4) if lats else 0.0,
            "peak_python_memory_kb": round(peak_mem_bytes / 1024.0, 2),
        },
        "live_llm_evaluation": live_llm_report,
        "cases": case_reports,
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def print_kit_summary(report: Dict[str, Any]) -> None:
    s = report["summary"]
    oc = report["orthogonal_core_demonstration"]["matched_payload_comparison"]
    print("=" * 90)
    print(f"Evaluation Kit: {report['title']} (domain='{report['domain']}')")
    print("Mode: Deterministic verification + scripted-feedback fixtures (no live LLM inference)")
    print("=" * 90)
    print(
        f"Orthogonal Cl(N,0) Recovery ({oc['k_bindings']} bound component-roles, d={oc['payload_dim']}): "
        f"Clifford max L2={oc['clifford_cl_n0']['max_l2_error']:.2e} "
        f"(cos={oc['clifford_cl_n0']['min_cosine']:.4f}, {oc['clifford_cl_n0']['storage_bytes_with_indices']} B incl. indices) | "
        f"Matched-payload HRR L2={oc['hrr_matched_payload']['mean_l2_error']:.4f} | "
        f"MAP L2={oc['map_vsa_matched_payload']['mean_l2_error']:.4f}"
    )
    print(
        f"Deterministic Suite: {s['exact_status_match']}/{s['n_cases']} ({s['accuracy_pct']}%) | "
        f"missed={s['missed_errors']}, false_rej={s['false_rejections']}, "
        f"scripted_corrected={s['scripted_fixture_corrected']}, unresolved={s['unresolved_cases']} | "
        f"same-unit swaps caught={s['same_unit_role_swaps_caught']}/{s['same_unit_role_swaps_total']} "
        f"(dim-only missed {s['same_unit_swaps_missed_by_dim_check_alone']}/{s['same_unit_role_swaps_total']}) | "
        f"verifier={s['mean_verifier_latency_ms']:.3f} ms, mem={s['peak_python_memory_kb']:.1f} KB"
    )
    print()
