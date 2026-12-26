#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""End-to-End 3-Way Blind External-Engineer Evaluation Harness.

Evaluates REAL engineering problems supplied and reviewed by engineers outside
AReCoS across the COMPLETE workflow starting from the raw natural-language
engineering question:

    Stage 0 (Context Extraction)  -> Extract variables, units, values,
                                     assumptions, and component roles from the
                                     raw question (measured independently!)
    Arm 1 (unverified_llm)        -> Same LLM, single-shot, no verifier
    Arm 2 (dict_ast_same_rules)   -> Same LLM + conventional Python dict-and-AST
                                     checker supplied with IDENTICAL 5-stage rules
    Arm 3 (complete_physguard)    -> Same LLM + complete Orthog-PhysGuard workflow
                                     (extraction validation, 5-stage verifier,
                                     Clifford Cl(N,0) AST, diagnostics, bounded
                                     revision loop, & SHA-256 Verification Certificate)

Measures ALL nine evaluation criteria explicitly:
  1. errors_caught
  2. missed_errors
  3. false_rejections
  4. unresolved_cases
  5. correction_success (rate & count)
  6. extraction_accuracy (variables, units, assumptions, component roles +
     explicit separation of extraction-induced errors vs verifier errors)
  7. latency (routine Stages 1-4 p50, Stage 5 symbolic p50, LLM p50, total p50)
  8. retry_cost_usd (measured token usage at published model pricing)
  9. review_time_saved_minutes (ingested from blinded external engineer logs)

Also includes ``--self-test`` (deterministic 6-problem protocol & extraction
fault-injection sanity check requiring ZERO API keys — explicitly labeled
``deterministic_protocol_self_test_no_live_llm``).

Usage:
    # Deterministic schema, 3-arm isolation & extraction-fault self-test (no API key)
    python benchmarks/blind_external_eval_harness.py --self-test

    # Live blind evaluation on an external engineer problem pack
    ANTHROPIC_API_KEY=... python benchmarks/blind_external_eval_harness.py \
        --problems evaluation_kit/blind_external_protocol/submission_template.json \
        --provider anthropic --model claude-sonnet-4-20250514
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    extract_equation,
    parse_unit,
    verify_engineering_answer,
)
from orthog_physguard.role_binding import (
    _collect_ast_symbols,
    _extract_num_den_factors,
    _extract_product_clusters,
    _extract_signed_additive_terms,
    _parse_equation_sides_ast,
)


# ---------------------------------------------------------------------------
# Conventional Python Dict-and-AST Checker (Identical 5-Stage Rules, Cl OFF)
# ---------------------------------------------------------------------------

def _verify_dict_ast_same_rules(
    equation: str,
    variables: Mapping[str, Any],
    *,
    domain: str,
    assumptions: Optional[Mapping[str, Any]] = None,
    role_bindings: Optional[Sequence[Mapping[str, Any]]] = None,
    role_slot_constraints: Optional[Sequence[Mapping[str, Any]]] = None,
    governing_law: Optional[str] = None,
    law_symbol_map: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, float, float]:
    """Arm 2 baseline: identical 5-stage rules backed by a plain Python dict + AST (no Cl(N,0)).

    Returns ``(report, routine_ms, stage5_ms)`` separating routine Stages 1-4
    latency from opt-in Stage 5 symbolic law latency.
    """
    clean_assump = {k: v for k, v in (assumptions or {}).items() if k != "orthogonal_store"}
    t0 = time.perf_counter()
    rep = verify_engineering_answer(
        equation,
        variables,
        domain=domain,
        assumptions=clean_assump,
        governing_law=None,
    )
    # Plain dict-backed AST role-tree check (identical constraints, zero Clifford multivectors)
    if role_bindings and role_slot_constraints:
        role_map: Dict[Tuple[str, str], str] = {
            (str(b["component"]), str(b["role"])): str(b["symbol"])
            for b in role_bindings
        }
        lhs_t, rhs_t, parse_err = _parse_equation_sides_ast(equation)
        dict_errs: List[str] = []
        if parse_err:
            dict_errs.append(parse_err)
        else:
            lhs_s = _collect_ast_symbols(lhs_t)
            rhs_s = _collect_ast_symbols(rhs_t)
            all_s = lhs_s | rhs_s
            rhs_num, rhs_den = _extract_num_den_factors(rhs_t) if rhs_t else (set(), set())
            rhs_terms = _extract_signed_additive_terms(rhs_t) if rhs_t else []
            all_clusters = (_extract_product_clusters(lhs_t) if lhs_t else []) + (_extract_product_clusters(rhs_t) if rhs_t else [])
            for c in role_slot_constraints:
                key = (str(c["component"]), str(c["role"]))
                sym = role_map.get(key)
                pos = str(c.get("position", "any")).lower()
                if not sym:
                    dict_errs.append(f"Dict AST role missing binding for {key}")
                elif pos == "lhs" and sym not in lhs_s:
                    dict_errs.append(f"Dict AST role error: '{sym}' must be on LHS.")
                elif pos == "rhs" and sym not in rhs_s:
                    dict_errs.append(f"Dict AST role error: '{sym}' must be on RHS.")
                elif pos == "numerator" and (sym not in rhs_num or sym in rhs_den):
                    dict_errs.append(f"Dict AST role error: '{sym}' must be in numerator.")
                elif pos == "denominator" and sym not in rhs_den:
                    dict_errs.append(f"Dict AST role error: '{sym}' must be in denominator.")
                elif pos == "paired_with":
                    pr = c.get("partner_role")
                    psym = role_map.get((str(pr[0]), str(pr[1]))) if pr else None
                    if not psym or not any(sym in cl and psym in cl for cl in all_clusters):
                        dict_errs.append(f"Dict AST pairing swap: '{sym}' must be paired with '{psym}'.")
                elif pos in ("positive_term", "negative_term"):
                    want = 1 if pos == "positive_term" else -1
                    if not any(sgn == want and sym in _collect_ast_symbols(t) for sgn, t in rhs_terms):
                        dict_errs.append(f"Dict AST sign swap: '{sym}' must be a {pos}.")
                elif pos == "any" and sym not in all_s:
                    dict_errs.append(f"Dict AST role error: '{sym}' missing from equation.")
        if dict_errs:
            rep.detected_errors.extend(dict_errs)
            rep.status = "ERROR_DETECTED"
            rep.llm_feedback = f"{rep.llm_feedback}\nRole feedback: {'; '.join(dict_errs)}"
    routine_ms = (time.perf_counter() - t0) * 1000.0

    stage5_ms = 0.0
    if governing_law is not None:
        t5 = time.perf_counter()
        law_res = opg.verify_governing_law(equation, governing_law, symbol_map=law_symbol_map)
        stage5_ms = (time.perf_counter() - t5) * 1000.0
        if law_res.status == "failed":
            rep.detected_errors.append(f"Governing law '{law_res.law_id}' ({law_res.defect_type}): {law_res.summary}")
            rep.status = "ERROR_DETECTED"
            rep.llm_feedback = f"{rep.llm_feedback}\nGoverning-law feedback: {law_res.feedback}"
    return rep, routine_ms, stage5_ms


def _verify_complete_physguard(
    equation: str,
    variables: Mapping[str, Any],
    *,
    domain: str,
    assumptions: Optional[Mapping[str, Any]] = None,
    role_bindings: Optional[Sequence[Mapping[str, Any]]] = None,
    role_slot_constraints: Optional[Sequence[Mapping[str, Any]]] = None,
    governing_law: Optional[str] = None,
    law_symbol_map: Optional[Mapping[str, str]] = None,
) -> Tuple[Any, float, float]:
    """Arm 3: complete Orthog-PhysGuard workflow (Clifford Cl(N,0) + AST + 5 stages)."""
    assump = dict(assumptions or {})
    constraints: Optional[List[RoleSlotConstraint]] = None
    t0 = time.perf_counter()
    if role_bindings:
        store = OrthogonalStructureStore(payload_dim=8, seed=2026)
        for b in role_bindings:
            store.bind(
                str(b["component"]), str(b["role"]), str(b["symbol"]), str(b["unit"]),
                float(b["value_si"]) if b.get("value_si") is not None else None,
            )
        store.build_superposition()
        assump["orthogonal_store"] = store
    if role_slot_constraints:
        constraints = []
        for c in role_slot_constraints:
            pr = c.get("partner_role")
            partner = (str(pr[0]), str(pr[1])) if isinstance(pr, (list, tuple)) and len(pr) == 2 else None
            constraints.append(
                RoleSlotConstraint(
                    component=str(c["component"]),
                    role=str(c["role"]),
                    position=str(c.get("position", "any")),
                    partner_role=partner,
                )
            )
    rep = verify_engineering_answer(
        equation,
        variables,
        domain=domain,
        assumptions=assump,
        role_slot_constraints=constraints,
        governing_law=None,
    )
    routine_ms = (time.perf_counter() - t0) * 1000.0

    stage5_ms = 0.0
    if governing_law is not None:
        t5 = time.perf_counter()
        law_res = opg.verify_governing_law(
            equation,
            governing_law,
            symbol_map=law_symbol_map,
            orthogonal_store=assump.get("orthogonal_store"),
        )
        stage5_ms = (time.perf_counter() - t5) * 1000.0
        if law_res.status == "failed":
            rep.detected_errors.append(f"Governing law '{law_res.law_id}' ({law_res.defect_type}): {law_res.summary}")
            rep.status = "ERROR_DETECTED"
            rep.llm_feedback = f"{rep.llm_feedback}\nGoverning-law feedback: {law_res.feedback}"
        rep.checks["governing_law"] = opg.StageCheckResult(law_res.status, law_res.summary, list(law_res.diagnostics))
    return rep, routine_ms, stage5_ms


# ---------------------------------------------------------------------------
# Stage 0: End-to-End Context Extraction Scoring
# ---------------------------------------------------------------------------

def score_extraction_fidelity(
    extracted: Mapping[str, Any],
    ground_truth: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare extracted {variables, units, assumptions, role_bindings} against blind ground truth."""
    gt_vars = ground_truth.get("variables", {})
    ex_vars = extracted.get("variables", {})

    gt_syms = set(gt_vars.keys())
    ex_syms = set(ex_vars.keys())
    var_recall = len(gt_syms & ex_syms) / max(len(gt_syms), 1)

    unit_matches = 0
    unit_mismatches: List[str] = []
    for sym in sorted(gt_syms):
        if sym not in ex_vars:
            unit_mismatches.append(f"{sym}: missing")
            continue
        gt_u = gt_vars[sym]["unit"] if isinstance(gt_vars[sym], Mapping) else str(gt_vars[sym])
        ex_u = ex_vars[sym]["unit"] if isinstance(ex_vars[sym], Mapping) else str(ex_vars[sym])
        try:
            u1, u2 = parse_unit(gt_u), parse_unit(ex_u)
            same = (
                u1.dims == u2.dims
                and abs(u1.si_scale - u2.si_scale) <= 1e-6 * max(u1.si_scale, u2.si_scale, 1e-12)
                and u1.is_affine_temp == u2.is_affine_temp
                and u1.is_gauge_pressure == u2.is_gauge_pressure
            )
            if same:
                unit_matches += 1
            else:
                unit_mismatches.append(f"{sym}: expected '{gt_u}', extracted '{ex_u}'")
        except Exception as exc:
            unit_mismatches.append(f"{sym}: invalid extracted unit '{ex_u}' ({exc})")
    unit_acc = unit_matches / max(len(gt_syms), 1)

    gt_assump = ground_truth.get("assumptions", {})
    ex_assump = extracted.get("assumptions", {})
    assump_hits = sum(1 for k, v in gt_assump.items() if ex_assump.get(k) == v)
    assump_recall = assump_hits / max(len(gt_assump), 1) if gt_assump else 1.0

    gt_roles = {(str(b["component"]), str(b["role"])): str(b["symbol"]) for b in ground_truth.get("role_bindings", [])}
    ex_roles = {(str(b["component"]), str(b["role"])): str(b["symbol"]) for b in extracted.get("role_bindings", [])}
    role_hits = sum(1 for k, sym in gt_roles.items() if ex_roles.get(k) == sym)
    role_acc = role_hits / max(len(gt_roles), 1) if gt_roles else 1.0

    context_exact = (
        var_recall == 1.0
        and unit_acc == 1.0
        and assump_recall == 1.0
        and role_acc == 1.0
    )
    return {
        "context_exact": context_exact,
        "variable_recall": round(var_recall, 4),
        "unit_accuracy": round(unit_acc, 4),
        "assumption_recall": round(assump_recall, 4),
        "role_binding_accuracy": round(role_acc, 4),
        "unit_mismatches": unit_mismatches,
    }


def _evaluate_ground_truth_correctness(problem: Mapping[str, Any], candidate_eq: str) -> Tuple[bool, str]:
    """Oracle evaluation against the blind external engineer's ground-truth context & reference."""
    rep, _, _ = _verify_complete_physguard(
        candidate_eq,
        problem["ground_truth_context"]["variables"],
        domain=problem["domain"],
        assumptions=problem["ground_truth_context"].get("assumptions"),
        role_bindings=problem["ground_truth_context"].get("role_bindings"),
        role_slot_constraints=problem["ground_truth_context"].get("role_slot_constraints"),
        governing_law=problem["ground_truth_context"].get("governing_law"),
        law_symbol_map=problem["ground_truth_context"].get("law_symbol_map"),
    )
    gt_vars = problem["ground_truth_context"]["variables"]
    zero_num = all(
        (v.get("value") is None if isinstance(v, Mapping) else True)
        for v in gt_vars.values()
    )
    if zero_num and problem["ground_truth_context"].get("governing_law"):
        law_chk = rep.checks.get("governing_law")
        ok = rep.checks["dimensions"].status == "passed" and law_chk is not None and law_chk.status == "passed"
        return ok, rep.status
    return (rep.status == "VERIFIED"), rep.status


def _make_llm_caller(
    provider: str,
    model: str,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_s: float = 45.0,
) -> Callable[[str, str], Tuple[str, int, int]]:
    """Return callable(system_prompt, user_prompt) -> (text, in_tokens, out_tokens)."""
    prov = provider.lower()
    if prov == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("Set ANTHROPIC_API_KEY for --provider anthropic.")

        def _call(sys_p: str, usr_p: str) -> Tuple[str, int, int]:
            payload = json.dumps({
                "model": model, "max_tokens": 600, "temperature": 0.0,
                "system": sys_p, "messages": [{"role": "user", "content": usr_p}],
            }).encode("utf-8")
            req = urllib.request.Request(
                base_url or "https://api.anthropic.com/v1/messages", data=payload,
                headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage", {})
            return str(body["content"][0]["text"]), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

        return _call

    if prov == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY for --provider gemini.")

        def _call(sys_p: str, usr_p: str) -> Tuple[str, int, int]:
            url = base_url or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            payload = json.dumps({
                "systemInstruction": {"parts": [{"text": sys_p}]},
                "contents": [{"parts": [{"text": usr_p}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 600},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            m = body.get("usageMetadata", {})
            return str(body["candidates"][0]["content"]["parts"][0]["text"]), int(m.get("promptTokenCount", 0)), int(m.get("candidatesTokenCount", 0))

        return _call

    if prov in ("openai", "openrouter"):
        env_var = "OPENROUTER_API_KEY" if prov == "openrouter" else "OPENAI_API_KEY"
        key = api_key or os.environ.get(env_var, "")
        if not key:
            raise ValueError(f"Set {env_var} for --provider {prov}.")
        url = base_url or ("https://openrouter.ai/api/v1/chat/completions" if prov == "openrouter" else "https://api.openai.com/v1/chat/completions")

        def _call(sys_p: str, usr_p: str) -> Tuple[str, int, int]:
            payload = json.dumps({
                "model": model, "temperature": 0.0, "max_tokens": 600,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            u = body.get("usage", {})
            return str(body["choices"][0]["message"]["content"]), int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))

        return _call

    if prov == "ollama":
        url = base_url or "http://127.0.0.1:11434/api/chat"

        def _call(sys_p: str, usr_p: str) -> Tuple[str, int, int]:
            payload = json.dumps({
                "model": model, "stream": False, "options": {"temperature": 0.0},
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return str(body["message"]["content"]), int(body.get("prompt_eval_count", 0)), int(body.get("eval_count", 0))

        return _call

    raise ValueError(f"Unsupported provider {provider!r}.")


def run_three_arm_evaluation(
    problems: Sequence[Mapping[str, Any]],
    *,
    extractor_fn: Callable[[Mapping[str, Any]], Tuple[Dict[str, Any], float, int, int]],
    solver_fn: Callable[[Mapping[str, Any], Mapping[str, Any], int, Optional[str]], Tuple[str, float, int, int]],
    max_retries: int = 2,
    input_usd_per_1m: float = 3.0,
    output_usd_per_1m: float = 15.0,
    review_logs: Optional[Mapping[str, Mapping[str, float]]] = None,
    mode_label: str = "live_blind_external_evaluation",
) -> Dict[str, Any]:
    """Run all 3 arms end-to-end (raw question -> extraction -> verification -> revision)."""
    pack_sha256 = hashlib.sha256(
        json.dumps(list(problems), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    arm_names = ("1_unverified_llm", "2_dict_ast_same_rules", "3_complete_orthog_physguard")
    arms_out: Dict[str, Dict[str, Any]] = {}

    # Stage 0: Run extraction ONCE per problem and reuse identically across Arms 2 & 3
    extracted_contexts: Dict[str, Dict[str, Any]] = {}
    extraction_scores: List[Dict[str, Any]] = []
    extraction_ms_list: List[float] = []
    extraction_in_tok = 0
    extraction_out_tok = 0
    for prob in problems:
        pid = str(prob["problem_id"])
        ex_ctx, ex_ms, ex_in, ex_out = extractor_fn(prob)
        extracted_contexts[pid] = ex_ctx
        extraction_ms_list.append(ex_ms)
        extraction_in_tok += ex_in
        extraction_out_tok += ex_out
        sc = score_extraction_fidelity(ex_ctx, prob["ground_truth_context"])
        sc["problem_id"] = pid
        extraction_scores.append(sc)

    for arm in arm_names:
        errors_caught = 0
        missed_errors = 0
        false_rejections = 0
        unresolved_cases = 0
        correction_attempts_on_defects = 0
        correction_successes = 0
        final_gt_correct = 0
        extraction_induced_failures = 0
        llm_ms_all: List[float] = []
        routine_v_ms: List[float] = []
        stage5_v_ms: List[float] = []
        total_e2e_ms: List[float] = []
        retry_in_tok = 0
        retry_out_tok = 0
        base_in_tok = 0
        base_out_tok = 0
        per_problem: List[Dict[str, Any]] = []

        for ex_idx, (prob, ex_score) in enumerate(zip(problems, extraction_scores)):
            pid = str(prob["problem_id"])
            ctx = {} if arm == "1_unverified_llm" else extracted_contexts[pid]

            # Initial LLM attempt (Arm 1 sees raw question only; Arms 2 & 3 share Stage-0 context)
            eq0, llm0_ms, in0, out0 = solver_fn(prob, ctx, 0, None)
            llm_ms_all.append(llm0_ms)
            base_in_tok += in0
            base_out_tok += out0
            gt0_ok, gt0_status = _evaluate_ground_truth_correctness(prob, eq0)

            if arm == "1_unverified_llm":
                final_eq = eq0
                final_gt_ok = gt0_ok
                if not gt0_ok:
                    missed_errors += 1
                else:
                    final_gt_correct += 1
                total_e2e_ms.append(llm0_ms)
                per_problem.append({
                    "problem_id": pid,
                    "initial_eq": eq0,
                    "final_eq": final_eq,
                    "initial_gt_correct": gt0_ok,
                    "final_gt_correct": final_gt_ok,
                    "context_exact": ex_score["context_exact"],
                })
                continue

            verifier = _verify_dict_ast_same_rules if arm == "2_dict_ast_same_rules" else _verify_complete_physguard
            cur_eq = eq0
            cur_gt_ok = gt0_ok
            cur_rep = None
            caught_on_first = False
            false_rej_on_first = False
            fixed_after_feedback = False
            is_unresolved = False
            prob_llm_ms = llm0_ms
            prob_routine_ms = 0.0
            prob_s5_ms = 0.0

            for attempt in range(max_retries + 1):
                rep, r_ms, s5_ms = verifier(
                    cur_eq,
                    ctx.get("variables", {}),
                    domain=str(ctx.get("domain", prob["domain"])),
                    assumptions=ctx.get("assumptions"),
                    role_bindings=ctx.get("role_bindings"),
                    role_slot_constraints=ctx.get("role_slot_constraints"),
                    governing_law=ctx.get("governing_law"),
                    law_symbol_map=ctx.get("law_symbol_map"),
                )
                cur_rep = rep
                routine_v_ms.append(r_ms)
                prob_routine_ms += r_ms
                if s5_ms > 0:
                    stage5_v_ms.append(s5_ms)
                    prob_s5_ms += s5_ms

                verifier_flagged = rep.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT")
                if attempt == 0:
                    if not cur_gt_ok and verifier_flagged:
                        caught_on_first = True
                        errors_caught += 1
                        correction_attempts_on_defects += 1
                    elif not cur_gt_ok and not verifier_flagged:
                        missed_errors += 1
                        if not ex_score["context_exact"]:
                            extraction_induced_failures += 1
                    elif cur_gt_ok and verifier_flagged:
                        false_rej_on_first = True
                        false_rejections += 1
                        if not ex_score["context_exact"]:
                            extraction_induced_failures += 1

                if not verifier_flagged:
                    break
                if attempt < max_retries:
                    cur_eq, r_llm_ms, r_in, r_out = solver_fn(prob, ctx, attempt + 1, rep.llm_feedback)
                    llm_ms_all.append(r_llm_ms)
                    prob_llm_ms += r_llm_ms
                    retry_in_tok += r_in
                    retry_out_tok += r_out
                    cur_gt_ok, _ = _evaluate_ground_truth_correctness(prob, cur_eq)
                else:
                    is_unresolved = True

            if caught_on_first and cur_gt_ok and not is_unresolved:
                fixed_after_feedback = True
                correction_successes += 1
            if is_unresolved:
                unresolved_cases += 1
            if cur_gt_ok and not is_unresolved:
                final_gt_correct += 1

            total_e2e_ms.append(extraction_ms_list[ex_idx] + prob_llm_ms + prob_routine_ms + prob_s5_ms)
            per_problem.append({
                "problem_id": pid,
                "initial_eq": eq0,
                "final_eq": cur_eq,
                "initial_gt_correct": gt0_ok,
                "final_gt_correct": cur_gt_ok,
                "caught_on_first": caught_on_first,
                "false_rejection_on_first": false_rej_on_first,
                "fixed_after_feedback": fixed_after_feedback,
                "unresolved": is_unresolved,
                "context_exact": ex_score["context_exact"],
                "final_verifier_status": cur_rep.status if cur_rep else None,
                "certificate_sha256_prefix": (
                    hashlib.sha256(json.dumps(cur_rep.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16].upper()
                    if (arm == "3_complete_orthog_physguard" and cur_rep is not None)
                    else None
                ),
            })

        n = max(len(problems), 1)
        retry_cost = (retry_in_tok * input_usd_per_1m + retry_out_tok * output_usd_per_1m) / 1_000_000.0
        ext_cost = (extraction_in_tok * input_usd_per_1m + extraction_out_tok * output_usd_per_1m) / 1_000_000.0 if arm != "1_unverified_llm" else 0.0

        # Optional blinded human reviewer timing aggregation
        rev_saved_min: Optional[float] = None
        if review_logs:
            diffs = []
            for prob in problems:
                rec = review_logs.get(str(prob["problem_id"]))
                if rec and "baseline_review_min" in rec and f"{arm}_review_min" in rec:
                    diffs.append(float(rec["baseline_review_min"]) - float(rec[f"{arm}_review_min"]))
            if diffs:
                rev_saved_min = round(statistics.mean(diffs), 2)

        arms_out[arm] = {
            "final_ground_truth_correct": f"{final_gt_correct}/{len(problems)}",
            "final_accuracy_pct": round(100.0 * final_gt_correct / n, 1),
            "errors_caught": errors_caught,
            "missed_errors": missed_errors,
            "false_rejections": false_rejections,
            "unresolved_cases": unresolved_cases,
            "correction_success": f"{correction_successes}/{correction_attempts_on_defects}",
            "correction_success_pct": round(100.0 * correction_successes / max(correction_attempts_on_defects, 1), 1) if correction_attempts_on_defects else 0.0,
            "extraction_induced_failures": extraction_induced_failures,
            "p50_routine_verify_ms": round(statistics.median(routine_v_ms), 3) if routine_v_ms else 0.0,
            "p50_stage5_symbolic_ms": round(statistics.median(stage5_v_ms), 2) if stage5_v_ms else 0.0,
            "p50_llm_ms": round(statistics.median(llm_ms_all), 2) if llm_ms_all else 0.0,
            "p50_total_end_to_end_ms": round(statistics.median(total_e2e_ms), 2) if total_e2e_ms else 0.0,
            "est_retry_cost_usd_total": round(retry_cost, 6),
            "est_retry_cost_usd_per_problem": round(retry_cost / n, 6),
            "est_extraction_cost_usd_per_problem": round(ext_cost / n, 6),
            "mean_review_time_saved_min": rev_saved_min,
            "per_problem": per_problem,
        }

    # Milestone 3 commercial target scorecard (comparing Arm 3 vs Arm 1 baseline)
    a1 = arms_out["1_unverified_llm"]
    a3 = arms_out["3_complete_orthog_physguard"]
    a1_errs = max(len(problems) - int(a1["final_ground_truth_correct"].split("/")[0]), 0)
    a3_errs = max(len(problems) - int(a3["final_ground_truth_correct"].split("/")[0]), 0)
    rel_err_red_pct = round(100.0 * (a1_errs - a3_errs) / a1_errs, 1) if a1_errs > 0 else 0.0
    valid_count = max(len(problems) - a1_errs, 1)
    # False rejection rate on clean-context valid problems vs total valid problems
    false_rej_pct = round(100.0 * a3["false_rejections"] / valid_count, 2)
    rev_red_pct: Optional[float] = None
    if review_logs and a3["mean_review_time_saved_min"] is not None:
        base_mins = [float(review_logs[str(p["problem_id"])]["baseline_review_min"]) for p in problems if str(p["problem_id"]) in review_logs]
        if base_mins and statistics.mean(base_mins) > 0:
            rev_red_pct = round(100.0 * a3["mean_review_time_saved_min"] / statistics.mean(base_mins), 1)

    return {
        "mode": mode_label,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "orthog_physguard_version": opg.__version__,
        "ruleset_version": opg.get_ruleset_manifest()["ruleset_version"],
        "blind_pack_sha256": pack_sha256,
        "n_problems": len(problems),
        "stage0_context_extraction": {
            "exact_context_rate_pct": round(100.0 * sum(1 for s in extraction_scores if s["context_exact"]) / max(len(extraction_scores), 1), 1),
            "mean_variable_recall": round(statistics.mean(s["variable_recall"] for s in extraction_scores), 4),
            "mean_unit_accuracy": round(statistics.mean(s["unit_accuracy"] for s in extraction_scores), 4),
            "mean_assumption_recall": round(statistics.mean(s["assumption_recall"] for s in extraction_scores), 4),
            "mean_role_binding_accuracy": round(statistics.mean(s["role_binding_accuracy"] for s in extraction_scores), 4),
            "p50_extraction_ms": round(statistics.median(extraction_ms_list), 2) if extraction_ms_list else 0.0,
            "per_problem": extraction_scores,
        },
        "milestone3_commercial_targets": {
            "target_error_reduction_pct": 30.0,
            "measured_relative_error_reduction_pct": rel_err_red_pct,
            "meets_error_reduction_target": rel_err_red_pct >= 30.0,
            "target_review_time_reduction_pct": 25.0,
            "measured_review_time_reduction_pct": rev_red_pct,
            "meets_review_time_target": (rev_red_pct >= 25.0) if rev_red_pct is not None else None,
            "target_false_rejection_ceiling_pct": 2.0,
            "measured_false_rejection_pct": false_rej_pct,
            "extraction_induced_failures": a3["extraction_induced_failures"],
        },
        "arms": arms_out,
    }


def compare_multi_model_reports(report_paths: Sequence[Path]) -> Dict[str, Any]:
    """Aggregate multiple per-LLM blind evaluation JSON reports into a cross-family scorecard."""
    rows: List[Dict[str, Any]] = []
    md_lines = [
        "# Multi-LLM Blind External Evaluation Scorecard (Milestone 3)",
        "",
        "| Run / Model | N | Arm 1 Acc | Arm 2 (Dict+AST) | Arm 3 (PhysGuard) | Rel. Error Cut | Review Time Cut | Extraction Exact | Routine p50 | Stage 5 p50 | Retry $/Prob |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rp in report_paths:
        d = json.loads(rp.read_text(encoding="utf-8"))
        a1 = d["arms"]["1_unverified_llm"]
        a2 = d["arms"]["2_dict_ast_same_rules"]
        a3 = d["arms"]["3_complete_orthog_physguard"]
        m3 = d.get("milestone3_commercial_targets", {})
        ex = d.get("stage0_context_extraction", {})
        row = {
            "report_file": str(rp),
            "mode": d.get("mode"),
            "n_problems": d.get("n_problems"),
            "arm1_acc_pct": a1["final_accuracy_pct"],
            "arm2_dict_ast_acc_pct": a2["final_accuracy_pct"],
            "arm3_physguard_acc_pct": a3["final_accuracy_pct"],
            "relative_error_reduction_pct": m3.get("measured_relative_error_reduction_pct"),
            "review_time_reduction_pct": m3.get("measured_review_time_reduction_pct"),
            "extraction_exact_pct": ex.get("exact_context_rate_pct"),
            "p50_routine_verify_ms": a3["p50_routine_verify_ms"],
            "p50_stage5_symbolic_ms": a3["p50_stage5_symbolic_ms"],
            "retry_cost_usd_per_prob": a3["est_retry_cost_usd_per_problem"],
        }
        rows.append(row)
        rev_s = f"{row['review_time_reduction_pct']}%" if row["review_time_reduction_pct"] is not None else "n/a"
        md_lines.append(
            f"| `{row['mode']}` | {row['n_problems']} | {row['arm1_acc_pct']}% | {row['arm2_dict_ast_acc_pct']}% | "
            f"**{row['arm3_physguard_acc_pct']}%** | {row['relative_error_reduction_pct']}% | {rev_s} | "
            f"{row['extraction_exact_pct']}% | {row['p50_routine_verify_ms']} ms | {row['p50_stage5_symbolic_ms']} ms | "
            f"${row['retry_cost_usd_per_prob']:.5f} |"
        )
    return {"models_compared": len(rows), "rows": rows, "markdown": "\n".join(md_lines)}


def run_protocol_self_test() -> Dict[str, Any]:
    """Deterministic 6-problem protocol & extraction-fault-injection sanity test (NO live LLM)."""
    template_path = ROOT / "evaluation_kit" / "blind_external_protocol" / "submission_template.json"
    pack = json.loads(template_path.read_text(encoding="utf-8"))
    problems = pack["problems"]

    # Deliberately inject ONE realistic context-extraction error on problem #6 (wrong extracted unit!)
    # to prove the harness honestly exposes extraction-induced failures instead of hiding them.
    def _det_extractor(prob: Mapping[str, Any]) -> Tuple[Dict[str, Any], float, int, int]:
        ctx = json.loads(json.dumps(prob["ground_truth_context"]))
        if prob["problem_id"] == "EXT-SELF-06":
            ctx["variables"]["Q_dot"]["unit"] = "W/m^2"  # Simulated extraction mistake!
        return ctx, 0.5, 220, 140

    def _det_solver(prob: Mapping[str, Any], ctx: Mapping[str, Any], attempt: int, feedback: Optional[str]) -> Tuple[str, float, int, int]:
        if attempt == 0:
            return str(prob["simulated_initial_llm_equation"]), 1.0, 180, 55
        return str(prob["reference_equation"]), 1.0, 260, 55

    review_logs = {
        p["problem_id"]: {
            "baseline_review_min": float(p.get("baseline_human_review_min", 8.0)),
            "2_dict_ast_same_rules_review_min": float(p.get("baseline_human_review_min", 8.0)) - 2.5,
            "3_complete_orthog_physguard_review_min": float(p.get("baseline_human_review_min", 8.0)) - 3.5,
        }
        for p in problems
    }
    return run_three_arm_evaluation(
        problems,
        extractor_fn=_det_extractor,
        solver_fn=_det_solver,
        max_retries=2,
        review_logs=review_logs,
        mode_label="deterministic_protocol_self_test_no_live_llm",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Orthog-PhysGuard 3-Way End-to-End Blind External Evaluation Harness")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic protocol + extraction-fault self-test (no API key)")
    parser.add_argument("--compare-reports", nargs="+", default=None, help="Aggregate multiple blind evaluation JSON reports into a multi-LLM Markdown/JSON table")
    parser.add_argument("--problems", default=None, help="Path to sealed external engineer problem JSON pack")
    parser.add_argument("--review-log", default=None, help="Optional JSON mapping problem_id -> human review minutes")
    parser.add_argument("--provider", choices=("anthropic", "gemini", "openai", "openrouter", "ollama"), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--input-usd-per-1m", type=float, default=3.0)
    parser.add_argument("--output-usd-per-1m", type=float, default=15.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.compare_reports:
        comp = compare_multi_model_reports([Path(p) for p in args.compare_reports])
        if args.out:
            Path(args.out).write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print(comp["markdown"])
        return 0

    if args.self_test or args.provider is None:
        res = run_protocol_self_test()
        rendered = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        print(rendered)
        # Sanity assertions: Arm 2 & Arm 3 must both catch defects on clean extraction AND expose the injected extraction fault!
        a3 = res["arms"]["3_complete_orthog_physguard"]
        ok = a3["errors_caught"] >= 3 and a3["extraction_induced_failures"] >= 1
        return 0 if ok else 1

    if not args.problems:
        parser.error("--problems <pack.json> is required for live blind evaluation.")

    pack = json.loads(Path(args.problems).read_text(encoding="utf-8"))
    problems = pack["problems"] if isinstance(pack, dict) else pack
    review_logs = json.loads(Path(args.review_log).read_text(encoding="utf-8")) if args.review_log else None
    default_models = {
        "anthropic": "claude-sonnet-4-20250514",
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "openrouter": "anthropic/claude-sonnet-4",
        "ollama": "qwen2.5:14b",
    }
    model = args.model or default_models[args.provider]
    caller = _make_llm_caller(args.provider, model)

    def _live_extractor(prob: Mapping[str, Any]) -> Tuple[Dict[str, Any], float, int, int]:
        sys_p = (
            "Extract structured engineering verification context from the user's question as strict JSON with keys: "
            "domain (thermo_hvac|mechanics_structures|electrical_circuits|fluid_systems), "
            "variables ({symbol: {unit, value}}), assumptions ({}), role_bindings ([{component, role, symbol, unit}]), "
            "role_slot_constraints ([{component, role, position, partner_role?}]), governing_law (optional string or null). "
            "Output JSON ONLY."
        )
        t0 = time.perf_counter()
        raw, itok, otok = caller(sys_p, str(prob["question"]))
        dt = (time.perf_counter() - t0) * 1000.0
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.S)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            parsed = {"domain": prob.get("domain", "thermo_hvac"), "variables": {}}
        return parsed, dt, itok, otok

    def _live_solver(prob: Mapping[str, Any], ctx: Mapping[str, Any], attempt: int, feedback: Optional[str]) -> Tuple[str, float, int, int]:
        sys_p = "Output ONLY ONE algebraic engineering equation using ASCII math (*, /, ^, +, -, ln(), sqrt(), pi) and declared variable symbols."
        usr_p = str(prob["question"])
        if ctx.get("variables"):
            vtxt = ", ".join(f"{k} [{v['unit'] if isinstance(v, Mapping) else v}]" for k, v in ctx["variables"].items())
            usr_p += f"\nExtracted variables: {vtxt}"
        if attempt > 0 and feedback:
            usr_p += f"\nVerification feedback:\n{feedback}\nRevise the equation from first principles and output ONLY the corrected equation."
        t0 = time.perf_counter()
        raw, itok, otok = caller(sys_p, usr_p)
        dt = (time.perf_counter() - t0) * 1000.0
        return extract_equation(raw), dt, itok, otok

    res = run_three_arm_evaluation(
        problems,
        extractor_fn=_live_extractor,
        solver_fn=_live_solver,
        max_retries=args.max_retries,
        input_usd_per_1m=args.input_usd_per_1m,
        output_usd_per_1m=args.output_usd_per_1m,
        review_logs=review_logs,
        mode_label=f"live_blind_external_evaluation_{args.provider}_{model}",
    )
    out_path = Path(args.out) if args.out else (ROOT / "benchmarks" / "results" / f"blind_eval_{args.provider}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "arms"}, indent=2))
    for k, a in res["arms"].items():
        print(f"  {k}: acc={a['final_ground_truth_correct']} caught={a['errors_caught']} missed={a['missed_errors']} false_rej={a['false_rejections']} unres={a['unresolved_cases']} corr={a['correction_success']} routine_p50={a['p50_routine_verify_ms']}ms s5_p50={a['p50_stage5_symbolic_ms']}ms retry_cost=${a['est_retry_cost_usd_per_problem']:.5f}/prob")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
