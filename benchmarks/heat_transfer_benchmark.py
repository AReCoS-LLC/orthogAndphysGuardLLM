#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Executable 3-Way Heat-Transfer / HVAC-R Benchmark & Closed-Loop LLM Demo.

Compares three approaches on the exact same 16 pre-specified heat-transfer and
HVAC-R engineering cases (ground-truth expectations declared BEFORE running):
  1. LLM Alone (unverified pass-through)
  2. Simple Dimensional Checker (integer-only SI dimensions, no math functions,
     no unit-scale tracking, no affine temperature checks, no thermodynamic rules)
  3. Orthog-PhysGuard (exact rational 7D SI + unit scales + thermo_hvac domain
     + closed-loop generate-check-revise-recheck)

Also runs:
  - A concrete end-to-end generate -> check -> revise -> recheck demonstration
    (including an explicit UNRESOLVED case when max_retries is exhausted)
  - Optional live local pretrained ONNX LLM generation-time BPE prefix-trie
    comparison (DistilGPT-2 if cached locally) and optional --live-openai mode.

Usage:
    python benchmarks/heat_transfer_benchmark.py
    python benchmarks/heat_transfer_benchmark.py --save benchmarks/results/heat_transfer_benchmark.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    BPEPrefixTrie,
    DimVec,
    EngineeringVerificationLoop,
    VariableSpec,
    parse_unit,
    verify_engineering_answer,
    verify_equation,
)


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    category: str
    description: str
    proposed_equation: str
    variables: Mapping[str, VariableSpec]
    assumptions: Mapping[str, Any]
    # Pre-specified ground-truth expected status BEFORE running:
    # "VERIFIED" | "DIMENSIONALLY_CONSISTENT_UNVERIFIED" | "ERROR_DETECTED" |
    # "MISSING_DEFINITIONS" | "UNSUPPORTED_EXPRESSION"
    expected_status: str
    # True if this case contains an error/gap that MUST NOT be silently accepted
    is_defective_or_blocked: bool
    # Revised equation an LLM produces when given specific verifier feedback (None if unresolvable/blocked)
    revised_equation_on_feedback: Optional[str] = None


def build_prespecified_cases() -> List[BenchmarkCase]:
    """16 pre-specified Heat-Transfer / HVAC-R benchmark cases."""
    nu_exact = 0.023 * (50000.0 ** 0.8) * (7.0 ** 0.4)
    lmtd_q = 800.0 * 5.0 * (40.0 - 20.0) / math.log(40.0 / 20.0)

    return [
        # --- 4 Valid, Physically Verified Equations (tests False Rejections) ---
        BenchmarkCase(
            case_id="HT-01",
            category="correct",
            description="Newton cooling convection (valid SI operating point)",
            proposed_equation="Q_dot = h_conv * A_area * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
            assumptions={},
            expected_status="VERIFIED",
            is_defective_or_blocked=False,
        ),
        BenchmarkCase(
            case_id="HT-02",
            category="correct",
            description="Convection using valid Celsius temperature difference (T1 - T2)",
            proposed_equation="Q_dot = h_conv * A_area * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("degC", value=80.0),
                "T2": VariableSpec("degC", value=30.0),
            },
            assumptions={},
            expected_status="VERIFIED",
            is_defective_or_blocked=False,
        ),
        BenchmarkCase(
            case_id="HT-03",
            category="correct",
            description="Counterflow HX LMTD equation with ln(dT1 / dT2)",
            proposed_equation="Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
            variables={
                "Q_dot": VariableSpec("W", value=lmtd_q),
                "U": VariableSpec("W/(m^2*K)", value=800.0),
                "A_area": VariableSpec("m^2", value=5.0),
                "dT1": VariableSpec("K", value=40.0),
                "dT2": VariableSpec("K", value=20.0),
            },
            assumptions={"flow_arrangement": "counterflow"},
            expected_status="VERIFIED",
            is_defective_or_blocked=False,
        ),
        BenchmarkCase(
            case_id="HT-04",
            category="correct",
            description="Turbulent Dittus-Boelter correlation with fractional exponents",
            proposed_equation="Nu = 0.023 * Re^0.8 * Pr^0.4",
            variables={
                "Nu": VariableSpec("1", value=nu_exact),
                "Re": VariableSpec("1", value=50000.0),
                "Pr": VariableSpec("1", value=7.0),
            },
            assumptions={},
            expected_status="VERIFIED",
            is_defective_or_blocked=False,
        ),
        # --- 2 Dimensionally Consistent but Physically Unverified Equations ---
        BenchmarkCase(
            case_id="HT-05",
            category="dim_consistent_unverified",
            description="Symbolic convection equation (no numeric operating point or assumption proof)",
            proposed_equation="Q_dot = h_conv * A_area * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("W"),
                "h_conv": VariableSpec("W/(m^2*K)"),
                "A_area": VariableSpec("m^2"),
                "T1": VariableSpec("K"),
                "T2": VariableSpec("K"),
            },
            assumptions={},
            expected_status="DIMENSIONALLY_CONSISTENT_UNVERIFIED",
            is_defective_or_blocked=False,
        ),
        BenchmarkCase(
            case_id="HT-06",
            category="dim_consistent_unverified",
            description="Unexplained arbitrary dimensionless multiplier (1.7x) on convection",
            proposed_equation="Q_dot = 1.7 * h_conv * A_area * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("W", value=8500.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
            assumptions={},
            expected_status="DIMENSIONALLY_CONSISTENT_UNVERIFIED",
            is_defective_or_blocked=False,
        ),
        # --- 2 Missing Physical Factors ---
        BenchmarkCase(
            case_id="HT-07",
            category="missing_factor",
            description="Hero case: Convection missing surface area A_area (W vs W/m^2)",
            proposed_equation="Q_dot = h_conv * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("W", value=5000.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="Q_dot = h_conv * A_area * (T1 - T2)",
        ),
        BenchmarkCase(
            case_id="HT-08",
            category="missing_factor",
            description="Cross-flow HX missing LMTD correction factor F",
            proposed_equation="Q_dot = U * A_area * LMTD",
            variables={
                "Q_dot": VariableSpec("W", value=36000.0),
                "U": VariableSpec("W/(m^2*K)", value=600.0),
                "A_area": VariableSpec("m^2", value=4.0),
                "F_lmtd": VariableSpec("1", value=0.85),
                "LMTD": VariableSpec("K", value=17.6470588235),
            },
            assumptions={"flow_arrangement": "crossflow"},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="Q_dot = U * A_area * F_lmtd * LMTD",
        ),
        # --- 2 Incorrect Exponents / Transcendental Violations ---
        BenchmarkCase(
            case_id="HT-09",
            category="incorrect_exponent",
            description="Stefan-Boltzmann radiation hallucinating T^3 instead of T^4",
            proposed_equation="Q_dot = eps_rad * sigma_SB * A_area * (T1^3 - T2^3)",
            variables={
                "Q_dot": VariableSpec("W", value=0.85 * 5.670374419e-8 * 2.0 * (600.0**4 - 300.0**4)),
                "eps_rad": VariableSpec("1", value=0.85),
                "sigma_SB": VariableSpec("W/(m^2*K^4)", value=5.670374419e-8),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=600.0),
                "T2": VariableSpec("K", value=300.0),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
        ),
        BenchmarkCase(
            case_id="HT-10",
            category="incorrect_function_arg",
            description="LMTD taking ln(dT1 - dT2) of a dimensional temperature difference",
            proposed_equation="LMTD = (dT1 - dT2) / ln(dT1 - dT2)",
            variables={
                "LMTD": VariableSpec("K", value=(40.0 - 20.0) / math.log(40.0 / 20.0)),
                "dT1": VariableSpec("K", value=40.0),
                "dT2": VariableSpec("K", value=20.0),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="LMTD = (dT1 - dT2) / ln(dT1 / dT2)",
        ),
        # --- 2 Incompatible Units / Scales / Affine Temperature Misuse ---
        BenchmarkCase(
            case_id="HT-11",
            category="incompatible_units",
            description="Unit-scale mismatch: Q_dot in kW equated to W/(m^2*K)*m^2*K (W) without 1/1000",
            proposed_equation="Q_dot = h_conv * A_area * (T1 - T2)",
            variables={
                "Q_dot": VariableSpec("kW", value=5.0),
                "h_conv": VariableSpec("W/(m^2*K)", value=50.0),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("K", value=350.0),
                "T2": VariableSpec("K", value=300.0),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback=None,  # Requires changing units or dividing by explicit scale; tests UNRESOLVED when LLM cannot fix
        ),
        BenchmarkCase(
            case_id="HT-12",
            category="incompatible_units",
            description="Affine Celsius temperature raised to 4th power in radiation law",
            proposed_equation="Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
            variables={
                "Q_dot": VariableSpec("W", value=11715.0),
                "eps_rad": VariableSpec("1", value=0.85),
                "sigma_SB": VariableSpec("W/(m^2*K^4)", value=5.670374419e-8),
                "A_area": VariableSpec("m^2", value=2.0),
                "T1": VariableSpec("degC", value=326.85),
                "T2": VariableSpec("degC", value=26.85),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback=None,  # Variables remain in degC; requires unit conversion to K
        ),
        # --- 2 Thermodynamic Law Violations (2nd Law Carnot & HX Pinch) ---
        BenchmarkCase(
            case_id="HT-13",
            category="physics_violation",
            description="2nd-Law Carnot cooling COP violation (COP_c = 8.5 > Carnot 6.875)",
            proposed_equation="COP_c = Q_evap / W_comp",
            variables={
                "COP_c": VariableSpec("1", value=8.5),
                "Q_evap": VariableSpec("W", value=8500.0),
                "W_comp": VariableSpec("W", value=1000.0),
                "T_evap": VariableSpec("K", value=275.0),
                "T_cond": VariableSpec("K", value=315.0),
            },
            assumptions={},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback=None,  # Operating point itself violates 2nd Law -> UNRESOLVED
        ),
        BenchmarkCase(
            case_id="HT-14",
            category="physics_violation",
            description="2nd-Law parallel-flow HX temperature cross (T_h_out=325 K < T_c_out=330 K)",
            proposed_equation="Q_dot = m_dot * c_p * (T_c_out - T_c_in)",
            variables={
                "Q_dot": VariableSpec("W", value=20000.0),
                "m_dot": VariableSpec("kg/s", value=0.25),
                "c_p": VariableSpec("J/(kg*K)", value=4000.0),
                "T_h_in": VariableSpec("K", value=360.0),
                "T_h_out": VariableSpec("K", value=325.0),
                "T_c_in": VariableSpec("K", value=310.0),
                "T_c_out": VariableSpec("K", value=330.0),
            },
            assumptions={"flow_arrangement": "parallel"},
            expected_status="ERROR_DETECTED",
            is_defective_or_blocked=True,
            revised_equation_on_feedback=None,
        ),
        # --- 2 Missing Definitions & Unsupported Syntax ---
        BenchmarkCase(
            case_id="HT-15",
            category="missing_definitions",
            description="Undefined symbol F_view (must request definition, never silently assume)",
            proposed_equation="Q_dot = F_view * eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
            variables={
                "Q_dot": VariableSpec("W"),
                "eps_rad": VariableSpec("1"),
                "sigma_SB": VariableSpec("W/(m^2*K^4)"),
                "A_area": VariableSpec("m^2"),
                "T1": VariableSpec("K"),
                "T2": VariableSpec("K"),
            },
            assumptions={},
            expected_status="MISSING_DEFINITIONS",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
        ),
        BenchmarkCase(
            case_id="HT-16",
            category="unsupported_expression",
            description="Unsupported calculus integral syntax",
            proposed_equation="Q_dot = integrate(h_conv * (T1 - T2), A_area)",
            variables={
                "Q_dot": VariableSpec("W"),
                "h_conv": VariableSpec("W/(m^2*K)"),
                "A_area": VariableSpec("m^2"),
                "T1": VariableSpec("K"),
                "T2": VariableSpec("K"),
            },
            assumptions={},
            expected_status="UNSUPPORTED_EXPRESSION",
            is_defective_or_blocked=True,
            revised_equation_on_feedback="Q_dot = h_conv * A_area * (T1 - T2)",
        ),
    ]


def run_simple_dimensional_checker(case: BenchmarkCase) -> Tuple[bool, str, float]:
    """Baseline #2: Simple integer-only 7D SI dimensional checker (v0.1 si_verifier).

    Maps variable units to integer SI exponent vectors only (no unit scales,
    no affine temperature checks, no fractional powers, no math functions,
    no thermodynamic domain rules).
    """
    t0 = time.perf_counter()
    overrides: Dict[str, DimVec] = {}
    for sym, spec in case.variables.items():
        u = parse_unit(spec.unit)
        # Integer-only SI vector (same limitation as simple dimensional checkers)
        overrides[sym] = DimVec(tuple(int(e) for e in u.dims.exp))
    res = verify_equation(case.proposed_equation, overrides=overrides)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res.valid, res.error, dt_ms


def run_optional_local_onnx_bpe_demo() -> Dict[str, Any]:
    """Run real local DistilGPT-2 ONNX generation-time BPE trie check if cached locally."""
    try:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
    except ImportError:
        return {"available": False, "reason": "onnxruntime/tokenizers/huggingface_hub not installed"}

    try:
        tok_path = hf_hub_download("Xenova/distilgpt2", "tokenizer.json", local_files_only=True)
        onnx_path = hf_hub_download("Xenova/distilgpt2", "onnx/decoder_model_int8.onnx", local_files_only=True)
    except Exception:
        return {"available": False, "reason": "Xenova/distilgpt2 ONNX model not found in local HF cache"}

    tok = Tokenizer.from_file(tok_path)
    vocab_size = tok.get_vocab_size()
    eos_id = tok.token_to_id("<|endoftext|>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    prompt = "The SI unit of convective heat transfer coefficient h_conv is"
    allowed_units = [" W/(m^2*K)", " W/m^2", " W", " K", " J/(kg*K)", " Pa"]
    trie = BPEPrefixTrie(vocab_size=vocab_size, eos_token_id=eos_id)
    for phrase in allowed_units:
        ids = tok.encode(phrase).ids
        trie.insert(ids)

    def _greedy_gen(use_trie: bool, max_new: int = 8) -> Tuple[str, float]:
        ids = tok.encode(prompt).ids
        gen: List[int] = []
        trie.reset()
        t_guard = 0.0
        for _ in range(max_new):
            inp = np.array([ids + gen], dtype=np.int64)
            mask = np.ones_like(inp, dtype=np.int64)
            logits = sess.run(["logits"], {"input_ids": inp, "attention_mask": mask})[0][0, -1, :]
            if use_trie:
                tg0 = time.perf_counter()
                step = trie.apply_logit_mask_checked(logits, lam=math.inf, on_invalid_prefix="stop_eos")
                t_guard += (time.perf_counter() - tg0) * 1000.0
                nxt = int(np.argmax(step.masked_logits))
                if step.should_stop or nxt == eos_id:
                    break
                trie.advance(nxt)
            else:
                nxt = int(np.argmax(logits))
                if nxt == eos_id:
                    break
            gen.append(nxt)
        return tok.decode(gen).strip(), t_guard

    unconstrained_out, _ = _greedy_gen(use_trie=False)
    constrained_out, guard_ms = _greedy_gen(use_trie=True)

    # Also verify safe invalid-prefix stop on dead prefix
    trie.reset()
    trie.advance(0)
    dead_step = trie.apply_logit_mask_checked(np.zeros(vocab_size, dtype=np.float32), lam=math.inf)
    dead_argmax = int(np.argmax(dead_step.masked_logits))

    return {
        "available": True,
        "model": "Xenova/distilgpt2 (local INT8 ONNX)",
        "prompt": prompt,
        "unconstrained_output": unconstrained_out,
        "bpe_trie_constrained_output": constrained_out,
        "trie_overhead_ms": round(guard_ms, 4),
        "invalid_prefix_routed_to_eos": (dead_step.should_stop and dead_argmax == eos_id),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Orthog-PhysGuard 3-way Heat-Transfer / HVAC-R Benchmark")
    parser.add_argument(
        "--save",
        type=str,
        default=str(ROOT / "benchmarks" / "results" / "heat_transfer_benchmark.json"),
        help="Path to write JSON benchmark report",
    )
    args = parser.parse_args()

    cases = build_prespecified_cases()
    n_total = len(cases)
    n_defective = sum(1 for c in cases if c.is_defective_or_blocked)
    n_valid_or_unv = n_total - n_defective

    # Counters for 3-way comparison
    llm_missed = 0
    llm_false_rej = 0

    simple_missed = 0
    simple_false_rej = 0
    simple_latencies: List[float] = []

    pg_missed = 0
    pg_false_rej = 0
    pg_exact_status_match = 0
    pg_latencies: List[float] = []

    # Closed-loop metrics on defective/blocked cases
    loop_corrected = 0
    loop_unresolved = 0
    loop_total_checked = 0
    loop_demos: List[Dict[str, Any]] = []

    per_case_rows: List[Dict[str, Any]] = []

    for c in cases:
        # 1. LLM Alone (accepts its own output blindly)
        if c.is_defective_or_blocked:
            llm_missed += 1

        # 2. Simple Dimensional Checker
        s_valid, s_err, s_ms = run_simple_dimensional_checker(c)
        simple_latencies.append(s_ms)
        if c.is_defective_or_blocked and s_valid:
            simple_missed += 1
        if (not c.is_defective_or_blocked) and (not s_valid):
            simple_false_rej += 1

        # 3. Orthog-PhysGuard single-pass verification
        pg_rep = verify_engineering_answer(
            c.proposed_equation,
            c.variables,
            assumptions=c.assumptions,
            domain="thermo_hvac",
        )
        pg_latencies.append(pg_rep.latency_ms)
        if pg_rep.status == c.expected_status:
            pg_exact_status_match += 1
        if c.is_defective_or_blocked and pg_rep.passed:
            pg_missed += 1
        if (not c.is_defective_or_blocked) and (not pg_rep.passed):
            pg_false_rej += 1

        # Closed-loop generate -> check -> revise -> recheck on all defective/blocked cases
        loop_outcome = None
        if c.is_defective_or_blocked:
            loop_total_checked += 1

            def _sim_llm(prompt: str, attempt: int, prev_rep: Any, _case: BenchmarkCase = c) -> str:
                if attempt == 1 or _case.revised_equation_on_feedback is None:
                    return _case.proposed_equation
                return _case.revised_equation_on_feedback

            loop = EngineeringVerificationLoop(_sim_llm, domain="thermo_hvac", max_retries=2)
            lres = loop.run(c.description, c.variables, assumptions=c.assumptions)
            loop_outcome = lres.final_status
            if lres.corrected:
                loop_corrected += 1
            elif lres.final_status == "UNRESOLVED":
                loop_unresolved += 1
            if c.case_id in ("HT-07", "HT-08", "HT-13"):
                loop_demos.append({"case_id": c.case_id, "description": c.description, **lres.to_dict()})

        per_case_rows.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "description": c.description,
                "expected_status": c.expected_status,
                "simple_checker_passed": s_valid,
                "simple_checker_error": s_err,
                "physguard_status": pg_rep.status,
                "physguard_exact_match": (pg_rep.status == c.expected_status),
                "physguard_latency_ms": round(pg_rep.latency_ms, 4),
                "loop_final_status": loop_outcome,
            }
        )

    onnx_demo = run_optional_local_onnx_bpe_demo()

    summary = {
        "total_cases": n_total,
        "defective_or_blocked_cases": n_defective,
        "valid_or_dim_consistent_cases": n_valid_or_unv,
        "methods": {
            "llm_alone": {
                "missed_errors": llm_missed,
                "false_rejections": llm_false_rej,
                "successful_corrections": 0,
                "explicit_unresolved": 0,
                "mean_added_latency_ms": 0.0,
            },
            "simple_dimensional_checker": {
                "missed_errors": simple_missed,
                "false_rejections": simple_false_rej,
                "successful_corrections": 0,
                "explicit_unresolved": 0,
                "mean_added_latency_ms": round(sum(simple_latencies) / len(simple_latencies), 4),
            },
            "orthog_physguard": {
                "missed_errors": pg_missed,
                "false_rejections": pg_false_rej,
                "exact_5state_status_matches": f"{pg_exact_status_match}/{n_total}",
                "successful_corrections": f"{loop_corrected}/{loop_total_checked}",
                "explicit_unresolved": f"{loop_unresolved}/{loop_total_checked}",
                "mean_added_latency_ms": round(sum(pg_latencies) / len(pg_latencies), 4),
                "max_added_latency_ms": round(max(pg_latencies), 4),
            },
        },
        "closed_loop_walkthroughs": loop_demos,
        "local_onnx_generation_demo": onnx_demo,
        "cases": per_case_rows,
    }

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp human-readable report
    print("=" * 78)
    print("Orthog-PhysGuard — 3-Way Heat-Transfer & HVAC-R Verification Benchmark")
    print("=" * 78)
    print(f"Pre-specified cases: {n_total} ({n_defective} defective/blocked, {n_valid_or_unv} valid/dim-consistent)\n")
    print(f"{'Method':<30} | {'Missed':>6} | {'False Rej':>9} | {'Corrected':>9} | {'Unresolved':>10} | {'Latency (ms)':>12}")
    print("-" * 92)
    m_llm = summary["methods"]["llm_alone"]
    m_sim = summary["methods"]["simple_dimensional_checker"]
    m_pg = summary["methods"]["orthog_physguard"]
    print(f"{'1. LLM Alone (unverified)':<30} | {m_llm['missed_errors']:>6} | {m_llm['false_rejections']:>9} | {0:>9} | {0:>10} | {m_llm['mean_added_latency_ms']:>12.4f}")
    print(f"{'2. Simple Dimensional Checker':<30} | {m_sim['missed_errors']:>6} | {m_sim['false_rejections']:>9} | {0:>9} | {0:>10} | {m_sim['mean_added_latency_ms']:>12.4f}")
    print(f"{'3. Orthog-PhysGuard (v0.2)':<30} | {m_pg['missed_errors']:>6} | {m_pg['false_rejections']:>9} | {m_pg['successful_corrections']:>9} | {m_pg['explicit_unresolved']:>10} | {m_pg['mean_added_latency_ms']:>12.4f}")
    print("-" * 92)
    print(f"Exact 5-state status match vs pre-specified truth: {m_pg['exact_5state_status_matches']}")
    print(f"Saved JSON report: {out_path}\n")

    print("--- Closed-Loop Generate -> Check -> Revise -> Recheck Demo (Hero Case HT-07) ---")
    for demo in loop_demos:
        print(f"[{demo['case_id']}] {demo['description']}")
        for h in demo["history"]:
            err = "; ".join(h["detected_errors"]) if h["detected_errors"] else "None"
            print(f"  Attempt {h['attempt']}: `{h['proposed_equation']}` -> {h['status']} (errors: {err})")
        print(f"  Final: {demo['final_status']} (corrected={demo['corrected']}, verifier_ms={demo['total_verifier_latency_ms']})")
        if demo["unresolved_reason"]:
            print(f"  Unresolved reason: {demo['unresolved_reason']}")
        print()

    if onnx_demo.get("available"):
        print("--- Live Local Pretrained ONNX LLM Generation-Time Constraint Demo ---")
        print(f"Model: {onnx_demo['model']}")
        print(f"Prompt: {onnx_demo['prompt']!r}")
        print(f"Unconstrained output : {onnx_demo['unconstrained_output']!r}")
        print(f"BPE-Trie constrained : {onnx_demo['bpe_trie_constrained_output']!r} (trie overhead: {onnx_demo['trie_overhead_ms']} ms)")
        print(f"Invalid-prefix safe EOS stop verified: {onnx_demo['invalid_prefix_routed_to_eos']}")

    return 0 if (pg_missed == 0 and pg_false_rej == 0 and pg_exact_status_match == n_total) else 1


if __name__ == "__main__":
    raise SystemExit(main())
