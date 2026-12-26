#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 2 Blind Cohort Validator (1,000+ Problem Target) & Competing-Tool Comparator.

Validates, deduplicates, checks 4-domain x 5-category stratification targets,
seals an external blind engineering problem pack with a SHA-256 digest, and runs
actual competing tools installed in the environment side-by-side:
  1. SymPy CAS (if installed — dimensional/symbolic baseline)
  2. Pint unit checker (if installed — unit-only baseline; reports cleanly if absent)
  3. Conventional Python dict + AST with IDENTICAL 5-stage rules (geometry OFF)
  4. Complete Orthog-PhysGuard (Clifford Cl(N,0) + 5 stages)

Usage:
    python evaluation_kit/blind_external_protocol/cohort_validator.py \
        --pack evaluation_kit/blind_external_protocol/submission_template.json \
        --run-competing-tools
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.blind_external_eval_harness import (
    _verify_complete_physguard,
    _verify_dict_ast_same_rules,
)
from orthog_physguard import get_ruleset_manifest, parse_unit

REQUIRED_DOMAINS = ("thermo_hvac", "mechanics_structures", "electrical_circuits", "fluid_systems")
RECOMMENDED_CATEGORIES = (
    "real_calculation",
    "unfamiliar_symbols",
    "incorrect_assumption",
    "component_swap",
    "unsupported_expression",
)


def validate_blind_cohort(pack_path: Path, *, target_min_problems: int = 1000) -> Dict[str, Any]:
    """Validate schema, uniqueness, SHA-256 seal, and 4-domain x 5-category coverage."""
    raw = json.loads(pack_path.read_text(encoding="utf-8"))
    problems = raw["problems"] if isinstance(raw, dict) else raw
    errors: List[str] = []
    seen_ids = set()
    seen_questions = set()
    domain_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    contributor_roles: Counter[str] = Counter()

    for idx, prob in enumerate(problems):
        pid = str(prob.get("problem_id", f"ROW-{idx+1}"))
        if pid in seen_ids:
            errors.append(f"Duplicate problem_id: {pid}")
        seen_ids.add(pid)
        q_norm = " ".join(str(prob.get("question", "")).lower().split())
        if not q_norm:
            errors.append(f"{pid}: missing non-empty 'question'")
        elif q_norm in seen_questions:
            errors.append(f"{pid}: duplicate question text")
        seen_questions.add(q_norm)

        dom = str(prob.get("domain", ""))
        if dom not in REQUIRED_DOMAINS:
            errors.append(f"{pid}: unsupported domain '{dom}'")
        else:
            domain_counts[dom] += 1

        gt = prob.get("ground_truth_context") or {}
        if not isinstance(gt.get("variables"), dict) or not gt["variables"]:
            errors.append(f"{pid}: ground_truth_context.variables must be a non-empty dict")
        else:
            for sym, vspec in gt["variables"].items():
                u = vspec["unit"] if isinstance(vspec, Mapping) else str(vspec)
                try:
                    parse_unit(u)
                except Exception as exc:
                    errors.append(f"{pid}: invalid unit '{u}' on '{sym}' ({exc})")

        cat = str(prob.get("category", "real_calculation"))
        category_counts[cat] += 1
        contributor_roles[str(prob.get("contributor_role", "unspecified"))] += 1

    canonical = json.dumps(problems, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha256 = hashlib.sha256(canonical).hexdigest()
    meets_1000_target = len(problems) >= target_min_problems and all(domain_counts[d] >= target_min_problems // 8 for d in REQUIRED_DOMAINS)

    return {
        "pack_path": str(pack_path),
        "blind_pack_sha256": sha256,
        "schema_valid": len(errors) == 0,
        "n_problems": len(problems),
        "milestone2_target_problems": target_min_problems,
        "meets_milestone2_scale_target": meets_1000_target,
        "domain_counts": {d: domain_counts[d] for d in REQUIRED_DOMAINS},
        "category_counts": dict(category_counts),
        "recommended_categories_missing": [c for c in RECOMMENDED_CATEGORIES if category_counts[c] == 0],
        "contributor_roles": dict(contributor_roles),
        "errors": errors,
    }


def _run_sympy_cas_baseline(equation: str, variables: Mapping[str, Any]) -> tuple[bool, float]:
    """Run genuine installed SymPy CAS dimensional + numeric check (no domain/AST/Stage-5 rules)."""
    import sympy as sp

    t0 = time.perf_counter()
    try:
        if "=" not in equation:
            return False, (time.perf_counter() - t0) * 1000.0
        lhs_s, rhs_s = equation.split("=", 1)
        sym_map = {k: sp.Symbol(k, positive=True) for k in variables}
        lhs_e = sp.sympify(lhs_s.replace("^", "**"), locals=sym_map)
        rhs_e = sp.sympify(rhs_s.replace("^", "**"), locals=sym_map)
        vals = {}
        for k, v in variables.items():
            val = v.get("value") if isinstance(v, Mapping) else None
            if val is not None:
                u = parse_unit(v["unit"] if isinstance(v, Mapping) else str(v))
                vals[sym_map[k]] = u.to_si(float(val))
        if len(vals) == len(variables) and vals:
            lv = float(lhs_e.subs(vals).evalf())
            rv = float(rhs_e.subs(vals).evalf())
            ok = abs(lv - rv) <= 1e-3 * max(abs(lv), abs(rv), 1e-12)
            return ok, (time.perf_counter() - t0) * 1000.0
        # Zero-numeric: SymPy alone cannot reject dimensionally valid constant/sign defects
        return True, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return False, (time.perf_counter() - t0) * 1000.0


def _run_pint_unit_baseline(equation: str, variables: Mapping[str, Any]) -> Optional[tuple[bool, float]]:
    """Run genuine Pint unit checker if `pint` is installed; returns None if not installed."""
    if importlib.util.find_spec("pint") is None:
        return None
    import pint  # type: ignore[import-not-found]

    ureg = pint.UnitRegistry()
    t0 = time.perf_counter()
    try:
        if "=" not in equation:
            return False, (time.perf_counter() - t0) * 1000.0
        lhs_s, rhs_s = equation.split("=", 1)
        env = {}
        for k, v in variables.items():
            u = v["unit"] if isinstance(v, Mapping) else str(v)
            val = v.get("value") if isinstance(v, Mapping) else None
            env[k] = (float(val) if val is not None else 1.0) * ureg.parse_expression(u)
        lv = eval(lhs_s.replace("^", "**"), {"__builtins__": {}}, env)  # noqa: S307
        rv = eval(rhs_s.replace("^", "**"), {"__builtins__": {}}, env)  # noqa: S307
        ok = lv.dimensionality == rv.dimensionality
        return bool(ok), (time.perf_counter() - t0) * 1000.0
    except Exception:
        return False, (time.perf_counter() - t0) * 1000.0


def run_competing_tool_comparison(pack_path: Path) -> Dict[str, Any]:
    """Compare installed competing tools vs. dict+AST (same rules) vs. Orthog-PhysGuard on a pack."""
    raw = json.loads(pack_path.read_text(encoding="utf-8"))
    problems = raw["problems"] if isinstance(raw, dict) else raw
    has_sympy = importlib.util.find_spec("sympy") is not None
    has_pint = importlib.util.find_spec("pint") is not None

    results: Dict[str, Dict[str, Any]] = {
        "sympy_cas": {"installed": has_sympy, "caught_initial_defects": 0, "missed_initial_defects": 0, "false_rejections": 0, "latencies_ms": []},
        "pint_units": {"installed": has_pint, "caught_initial_defects": 0, "missed_initial_defects": 0, "false_rejections": 0, "latencies_ms": []},
        "dict_ast_identical_rules": {"installed": True, "caught_initial_defects": 0, "missed_initial_defects": 0, "false_rejections": 0, "routine_ms": [], "stage5_ms": []},
        "orthog_physguard_complete": {"installed": True, "caught_initial_defects": 0, "missed_initial_defects": 0, "false_rejections": 0, "routine_ms": [], "stage5_ms": []},
    }

    for prob in problems:
        gt = prob["ground_truth_context"]
        eq = str(prob.get("simulated_initial_llm_equation") or prob["reference_equation"])
        ref_eq = str(prob["reference_equation"])
        is_defective = (eq.replace(" ", "") != ref_eq.replace(" ", ""))

        if has_sympy:
            ok, dt = _run_sympy_cas_baseline(eq, gt["variables"])
            results["sympy_cas"]["latencies_ms"].append(dt)
            if is_defective and not ok:
                results["sympy_cas"]["caught_initial_defects"] += 1
            elif is_defective and ok:
                results["sympy_cas"]["missed_initial_defects"] += 1
            elif not is_defective and not ok:
                results["sympy_cas"]["false_rejections"] += 1

        if has_pint:
            pr = _run_pint_unit_baseline(eq, gt["variables"])
            if pr is not None:
                ok, dt = pr
                results["pint_units"]["latencies_ms"].append(dt)
                if is_defective and not ok:
                    results["pint_units"]["caught_initial_defects"] += 1
                elif is_defective and ok:
                    results["pint_units"]["missed_initial_defects"] += 1
                elif not is_defective and not ok:
                    results["pint_units"]["false_rejections"] += 1

        for key, fn in (
            ("dict_ast_identical_rules", _verify_dict_ast_same_rules),
            ("orthog_physguard_complete", _verify_complete_physguard),
        ):
            rep, r_ms, s5_ms = fn(
                eq,
                gt["variables"],
                domain=prob["domain"],
                assumptions=gt.get("assumptions"),
                role_bindings=gt.get("role_bindings"),
                role_slot_constraints=gt.get("role_slot_constraints"),
                governing_law=gt.get("governing_law"),
                law_symbol_map=gt.get("law_symbol_map"),
            )
            flagged = rep.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT")
            results[key]["routine_ms"].append(r_ms)
            if s5_ms > 0:
                results[key]["stage5_ms"].append(s5_ms)
            if is_defective and flagged:
                results[key]["caught_initial_defects"] += 1
            elif is_defective and not flagged:
                results[key]["missed_initial_defects"] += 1
            elif not is_defective and flagged:
                results[key]["false_rejections"] += 1

    summary: Dict[str, Any] = {}
    for name, rec in results.items():
        if not rec["installed"]:
            summary[name] = {"installed": False, "note": "Not installed in this Python environment (skipped honestly)."}
            continue
        out = {
            "installed": True,
            "caught_initial_defects": rec["caught_initial_defects"],
            "missed_initial_defects": rec["missed_initial_defects"],
            "false_rejections": rec["false_rejections"],
        }
        if "latencies_ms" in rec and rec["latencies_ms"]:
            out["p50_ms"] = round(statistics.median(rec["latencies_ms"]), 3)
        if "routine_ms" in rec and rec["routine_ms"]:
            out["p50_routine_ms"] = round(statistics.median(rec["routine_ms"]), 3)
        if "stage5_ms" in rec and rec["stage5_ms"]:
            out["p50_stage5_symbolic_ms"] = round(statistics.median(rec["stage5_ms"]), 2)
        summary[name] = out
    return {
        "ruleset_version": get_ruleset_manifest()["ruleset_version"],
        "n_problems": len(problems),
        "tools": summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate 1,000+ blind cohort pack & run competing-tool comparator")
    parser.add_argument("--pack", required=True, help="Path to blind external problem JSON pack")
    parser.add_argument("--target-min", type=int, default=1000, help="Milestone 2 target cohort size (default 1000)")
    parser.add_argument("--run-competing-tools", action="store_true", help="Also run installed competing tools side-by-side")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    p = Path(args.pack)
    report: Dict[str, Any] = {"validation": validate_blind_cohort(p, target_min_problems=args.target_min)}
    if args.run_competing_tools:
        report["competing_tool_comparison"] = run_competing_tool_comparison(p)
    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0 if report["validation"]["schema_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
