#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Pre-Publish Scientific Integrity, Browser Demo, Benchmark & Claim Gate.

Refuses CI / publication on ANY regression across five hard gates:
  P1  Browser Demo Execution Gate (executes the real JS in docs/index.html via Node.js):
      - Editing counterflow LMTD RHS (* 2) MUST return ERROR_DETECTED (never VERIFIED)
      - Missing-area W vs W/m^2 MUST fail dimensions & mark numerical UNVERIFIED (no % across incompatible units)
      - Undefined variable -> MISSING_DEFINITIONS; integrate/diff -> UNSUPPORTED_EXPRESSION; 1.7x -> UNVERIFIED
      - Interactive Orthogonal Core Cl(N,0) widget MUST achieve < 1e-12 L2 error & catch same-unit swaps
  P2  SDK Dimensional-Before-Numerical Invariant Gate across all 4 domain packages
  P3  Benchmark Scientific Integrity Gate:
      - All 4 ablation variants consume role_masks (no role-mask confound) & test > 3 clauses
      - Identical payloads + exact Sparse TPR / Direct Indexed baselines + real byte accounting
      - Deterministic fixtures separated from live LLM inference; ONNX deployment-derived vs oracle labeled
  P4  4-Domain Evaluation Kit Completeness & Same-Unit Role-Swap Gate
  P5  Landing Page & README Claim-Discipline, Traceability & JSON-Sync Gate

Usage:
    python checks/publish_gate.py
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import List

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import VariableSpec, verify_engineering_answer


def gate_p1_browser_demo(findings: List[str]) -> None:
    html_path = ROOT / "docs" / "index.html"
    if not html_path.is_file():
        findings.append("P1 docs/index.html is missing.")
        return
    html = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    if not scripts:
        findings.append("P1 docs/index.html contains no inline <script> demo engine.")
        return
    js_bundle = "\n".join(scripts)

    # Execute the actual browser demo JS engine in Node with a minimal DOM stub
    node_harness = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[1], "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]).join("\n");
const elems = {};
function makeEl(id) {
  return { id, value: "", innerHTML: "", textContent: "", style: {}, classList: { add(){}, remove(){} } };
}
global.document = {
  getElementById: (id) => (elems[id] ||= makeEl(id)),
  querySelector: () => makeEl("q"),
  querySelectorAll: () => [],
};
const fn = new Function(scripts + "\nreturn { evaluateDemoEquation, runOrthogonalDemo, PRESETS, computeUnverifiedNote };");
const api = fn();
const errs = [];

function chk(cond, msg) { if (!cond) errs.push(msg); }

// 1. Counterflow LMTD multiplied by 2 MUST fail numerically (never VERIFIED!)
const lmtd2 = api.evaluateDemoEquation("Q_dot = 2 * U * A_area * (dT1 - dT2) / ln(dT1 / dT2)", api.PRESETS.valid_lmtd);
chk(lmtd2.status === "ERROR_DETECTED", "LMTD*2 expected ERROR_DETECTED, got " + lmtd2.status);
chk(lmtd2.stages.numerical[0] === "failed", "LMTD*2 expected numerical=failed, got " + lmtd2.stages.numerical[0]);

// 2. Valid counterflow LMTD MUST pass
const lmtdOk = api.evaluateDemoEquation("Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)", api.PRESETS.valid_lmtd);
chk(lmtdOk.status === "VERIFIED", "LMTD valid expected VERIFIED, got " + lmtdOk.status);

// 3. Missing-area convection (W vs W/m^2) MUST fail dimensions & mark numerical UNVERIFIED (NO % mismatch!)
const missA = api.evaluateDemoEquation("Q_dot = h_conv * (T1 - T2)", api.PRESETS.missing_area);
chk(missA.status === "ERROR_DETECTED", "Missing area expected ERROR_DETECTED, got " + missA.status);
chk(missA.stages.dimensions[0] === "failed", "Missing area expected dimensions=failed, got " + missA.stages.dimensions[0]);
chk(missA.stages.numerical[0] === "unverified", "Missing area expected numerical=unverified (no W vs W/m2 comparison), got " + missA.stages.numerical[0]);
chk(!/%/.test(missA.stages.numerical[1]), "Missing area numerical message must not report % mismatch across incompatible units: " + missA.stages.numerical[1]);

// 4. Revised convection MUST pass VERIFIED and MUST NOT keep stale missing-area text in the left pane
const okA = api.evaluateDemoEquation("Q_dot = h_conv * A_area * (T1 - T2)", api.PRESETS.missing_area);
chk(okA.status === "VERIFIED", "Revised convection expected VERIFIED, got " + okA.status);
const okNote = api.computeUnverifiedNote("Q_dot = h_conv * (T1 - T2)*A_area", api.PRESETS.missing_area, okA);
chk(!/off by a factor of A_area|disguised as total heat rate/i.test(okNote), "Stale missing-area risk note leaked after equation was fixed: " + okNote);

// 5. ln(dT1 - dT2) MUST fail dimensions & skip numerical
const badLn = api.evaluateDemoEquation("Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 - dT2)", api.PRESETS.valid_lmtd);
chk(badLn.status === "ERROR_DETECTED" && badLn.stages.dimensions[0] === "failed" && badLn.stages.numerical[0] === "unverified",
    "ln(dT1-dT2) failed check: " + JSON.stringify(badLn));

// 6. Carnot 2nd-law violation MUST fail physical_constraints
const carnot = api.evaluateDemoEquation("COP_c = Q_evap / W_comp", api.PRESETS.carnot_fail);
chk(carnot.status === "ERROR_DETECTED" && carnot.stages.physical_constraints[0] === "failed", "Carnot failed check: " + carnot.status);

// 7. Arbitrary 1.7x factor MUST return DIMENSIONALLY_CONSISTENT_UNVERIFIED
const unv = api.evaluateDemoEquation("Q_dot = 1.7 * h_conv * A_area * (T1 - T2)", api.PRESETS.unverified_mult);
chk(unv.status === "DIMENSIONALLY_CONSISTENT_UNVERIFIED", "1.7x expected DIMENSIONALLY_CONSISTENT_UNVERIFIED, got " + unv.status);

// 8. Undefined symbol MUST return MISSING_DEFINITIONS
const missSym = api.evaluateDemoEquation("Q_dot = unknown_coeff * h_conv * A_area * (T1 - T2)", api.PRESETS.missing_area);
chk(missSym.status === "MISSING_DEFINITIONS", "Undefined symbol expected MISSING_DEFINITIONS, got " + missSym.status);

// 9. Unsupported calculus MUST return UNSUPPORTED_EXPRESSION
const unsup = api.evaluateDemoEquation("Q_dot = integrate(h_conv * (T1 - T2), A_area)", api.PRESETS.unsupported);
chk(unsup.status === "UNSUPPORTED_EXPRESSION", "integrate() expected UNSUPPORTED_EXPRESSION, got " + unsup.status);

// 9b. Unit-scale kW vs W trap MUST fail dimensions & skip numeric; coherent W revision MUST pass
const kwBad = api.evaluateDemoEquation("Q_kW = U * A_area * dT_lm", api.PRESETS.kw_scale_fail);
chk(kwBad.status === "ERROR_DETECTED" && kwBad.stages.dimensions[0] === "failed" && kwBad.stages.numerical[0] === "unverified",
    "kW vs W trap failed check: " + JSON.stringify(kwBad));
const kwOk = api.evaluateDemoEquation("Q_W = U * A_area * dT_lm", api.PRESETS.kw_scale_fail);
chk(kwOk.status === "VERIFIED", "Coherent W revision expected VERIFIED, got " + kwOk.status);

// 9c. Affine degC^4 trap MUST fail dimensions & skip numeric; Kelvin K^4 revision MUST pass
const cBad = api.evaluateDemoEquation("Q_dot = eps_rad * sigma_SB * A_area * (T1_C^4 - T2_C^4)", api.PRESETS.affine_degc_fail);
chk(cBad.status === "ERROR_DETECTED" && cBad.stages.dimensions[0] === "failed" && cBad.stages.numerical[0] === "unverified",
    "Affine degC^4 trap failed check: " + JSON.stringify(cBad));
const cOk = api.evaluateDemoEquation("Q_dot = eps_rad * sigma_SB * A_area * (T1_K^4 - T2_K^4)", api.PRESETS.affine_degc_fail);
chk(cOk.status === "VERIFIED", "Kelvin K^4 revision expected VERIFIED, got " + cOk.status);

// 10. Interactive Orthogonal Core Cl(N,0) engine MUST recover with < 1e-12 L2 error & nonzero non-orth interference
const orthRes = api.runOrthogonalDemo("mechanics", 0, true);
chk(orthRes && orthRes.cliffordL2Error < 1e-12, "Orthogonal core Cl(N,0) L2 error too large: " + (orthRes && orthRes.cliffordL2Error));
chk(orthRes && orthRes.cliffordCrosstalk < 1e-12, "Orthogonal core crosstalk too large: " + (orthRes && orthRes.cliffordCrosstalk));
chk(orthRes && orthRes.nonOrthInterference > 0.05, "Expected measurable non-orthogonal interference: " + (orthRes && orthRes.nonOrthInterference));
chk(orthRes && orthRes.swapDetected === true, "Expected same-unit swap detection to be true");

if (errs.length) {
  console.error(errs.join("\n"));
  process.exit(1);
}
console.log("P1_OK");
"""
    proc = subprocess.run(
        ["node", "-e", node_harness, str(html_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        findings.append(f"P1 Browser demo JS gate failed:\n{proc.stderr.strip() or proc.stdout.strip()}")


def gate_p2_sdk_dim_before_numeric(findings: List[str]) -> None:
    checks = [
        ("thermo_hvac", "Q_dot = h_conv * (T1 - T2)", {
            "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
            "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
        }),
        ("mechanics_structures", "sigma_b = M_wall / I_xx", {
            "sigma_b": VariableSpec("Pa", 80e6), "M_wall": VariableSpec("N*m", 8000.0), "I_xx": VariableSpec("m^4", 5e-6),
        }),
        ("electrical_circuits", "P_R2 = I_b1 * R_2", {
            "P_R2": VariableSpec("W", 0.12), "I_b1": VariableSpec("A", 0.02), "R_2": VariableSpec("Ohm", 300.0),
        }),
        ("fluid_systems", "h_f = f_darcy * (L_pipe / D_pipe) * (v_1^2 / 2)", {
            "h_f": VariableSpec("m", 2.55), "f_darcy": VariableSpec("1", 0.02),
            "L_pipe": VariableSpec("m", 100.0), "D_pipe": VariableSpec("m", 0.16), "v_1": VariableSpec("m/s", 2.0),
        }),
    ]
    for dom, eq, vs in checks:
        rep = verify_engineering_answer(eq, vs, domain=dom)
        if rep.checks["dimensions"].status != "failed":
            findings.append(f"P2 [{dom}] expected dimensions=failed on '{eq}', got {rep.checks['dimensions'].status}")
        if rep.checks["numerical"].status != "unverified":
            findings.append(
                f"P2 [{dom}] numerical check ran across incompatible dimensions on '{eq}': "
                f"status={rep.checks['numerical'].status}, summary={rep.checks['numerical'].summary}"
            )


def gate_p3_benchmark_integrity(findings: List[str]) -> None:
    # 3a. Binding benchmark: identical payloads + exact baselines + byte accounting
    bind_path = ROOT / "benchmarks" / "results" / "algebraic_capacity_and_binding.json"
    if not bind_path.is_file():
        findings.append("P3 missing benchmarks/results/algebraic_capacity_and_binding.json")
    else:
        bdata = json.loads(bind_path.read_text(encoding="utf-8"))
        if not bdata.get("identical_payloads_across_all_methods"):
            findings.append("P3 algebraic_capacity_and_binding.json does not confirm identical payloads across all methods.")
        rows = bdata.get("capacity_and_binding_comparison", [])
        if not rows:
            findings.append("P3 algebraic_capacity_and_binding.json has empty comparison rows.")
        else:
            r0 = rows[0]
            for req in ("clifford_cl_n0", "sparse_tpr_exact_baseline", "direct_role_indexed_exact_baseline", "hrr_identical_payload", "map_vsa_identical_payload"):
                if req not in r0:
                    findings.append(f"P3 binding benchmark missing required method key '{req}'.")
            if "total_bytes_incl_indices_and_roles" not in r0.get("clifford_cl_n0", {}):
                findings.append("P3 binding benchmark missing real byte memory accounting (incl. sparse indices & roles).")

    # 3b. Internal ablation: role-mask sensitivity across ALL 4 variants & > 3 clauses
    abl_path = ROOT / "benchmarks" / "results" / "llm_internal_structure_ablation.json"
    if not abl_path.is_file():
        findings.append("P3 missing benchmarks/results/llm_internal_structure_ablation.json")
    else:
        adata = json.loads(abl_path.read_text(encoding="utf-8"))
        if not adata.get("equivalent_role_masks_for_all_variants"):
            findings.append("P3 internal ablation does not enforce equivalent role_masks across all variants.")
        deltas = adata.get("role_mask_sensitivity_max_logit_delta", {})
        for v in ("baseline", "non_orth_projection", "hrr_hadamard_vsa", "orthog_subspace"):
            if deltas.get(v, 0.0) <= 1e-6:
                findings.append(f"P3 internal ablation variant '{v}' failed role_mask sensitivity check (delta={deltas.get(v)}).")
        clauses = adata.get("config", {}).get("clauses_tested", [])
        if not any(c > 3 for c in clauses):
            findings.append(f"P3 internal ablation must test beyond 3 clauses; got clauses_tested={clauses}.")

    # Live code-level check that all 4 variants in llm_internal_structure_ablation.py actually use role_masks
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "abl_mod", ROOT / "benchmarks" / "llm_internal_structure_ablation.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.verify_all_variants_use_role_masks(["baseline", "non_orth_projection", "hrr_hadamard_vsa", "orthog_subspace"])
    except Exception as exc:
        findings.append(f"P3 live role-mask isolation check failed: {exc}")

    # 3c. 24-case & ONNX benchmark: no mislabeled LLM Alone for scripted fixtures; deployment-derived trie present
    hv_path = ROOT / "benchmarks" / "results" / "hvac_comprehensive_benchmark.json"
    if not hv_path.is_file():
        findings.append("P3 missing benchmarks/results/hvac_comprehensive_benchmark.json")
    else:
        hdata = json.loads(hv_path.read_text(encoding="utf-8"))
        if "deterministic_verification_comparison" not in hdata:
            findings.append("P3 hvac_comprehensive_benchmark.json must label 24-case suite under 'deterministic_verification_comparison'.")
        if "llm_alone" in hdata.get("deterministic_verification_comparison", {}):
            findings.append("P3 deterministic fixture suite must not label pre-supplied defective equations as 'llm_alone'.")
        onnx = hdata.get("realistic_onnx_orthogonal_study", {})
        if onnx.get("available"):
            for mr in onnx.get("models", []):
                modes = mr.get("modes", {})
                if "deployment_derived_dim_trie" not in modes:
                    findings.append(f"P3 ONNX study ({mr.get('model')}) missing zero-oracle 'deployment_derived_dim_trie'.")
                if "supplied_constraint_trie_oracle" not in modes:
                    findings.append(f"P3 ONNX study ({mr.get('model')}) missing explicitly labeled 'supplied_constraint_trie_oracle'.")
                for mn, mv in modes.items():
                    if "mean_total_llm_plus_guard_ms" not in mv or "mean_guard_overhead_ms" not in mv:
                        findings.append(f"P3 ONNX mode '{mn}' must separate guard overhead from total LLM latency.")

    # 3d. Independent 64-case cross-domain + SymPy CAS + coupled chains + 500-eq fuzz benchmark
    ind_path = ROOT / "benchmarks" / "results" / "independent_cross_domain_and_baseline.json"
    if not ind_path.is_file():
        findings.append("P3 missing benchmarks/results/independent_cross_domain_and_baseline.json")
    else:
        idata = json.loads(ind_path.read_text(encoding="utf-8"))
        sa = idata.get("study_a_64_unseen_5_way_baseline_comparison", {})
        pg = sa.get("methods", {}).get("5_orthog_physguard_v022", {})
        if pg.get("missed_errors", 1) != 0 or pg.get("false_rejections", 1) != 0:
            findings.append(f"P3d independent 64-case benchmark has errors: {pg}")
        sb = idata.get("study_b_coupled_multi_equation_chains", {})
        if sb.get("chains_accuracy_pct", 0.0) < 100.0:
            findings.append(f"P3d coupled chains benchmark below 100%: {sb.get('chains_exact')}")
        sc = idata.get("study_c_500_eq_adversarial_fuzz_and_latency", {})
        if sc.get("unhandled_exceptions", 1) != 0:
            findings.append(f"P3d 500-eq fuzz stress test had crashes: {sc.get('unhandled_exceptions')}")

    # 3e. Stage 5 exact symbolic governing-law benchmark (40 zero-numeric cases)
    law_path = ROOT / "benchmarks" / "results" / "exact_governing_law_benchmark.json"
    if not law_path.is_file():
        findings.append("P3 missing benchmarks/results/exact_governing_law_benchmark.json")
    else:
        ldata = json.loads(law_path.read_text(encoding="utf-8"))
        s5 = ldata.get("methods", {}).get("orthog_physguard_5stage", {})
        if s5.get("missed_defects", 1) != 0 or s5.get("false_rejections", 1) != 0:
            findings.append(f"P3e exact governing-law benchmark failed: {s5}")

    # 3f. N=240 previously unseen cross-domain benchmark + Clifford vs AST isolation
    u240_path = ROOT / "benchmarks" / "results" / "unseen_240_benchmark.json"
    if not u240_path.is_file():
        findings.append("P3 missing benchmarks/results/unseen_240_benchmark.json")
    else:
        udata = json.loads(u240_path.read_text(encoding="utf-8"))
        m6 = udata.get("methods", {}).get("6_orthog_physguard_complete", {})
        m5 = udata.get("methods", {}).get("5_conventional_ast_dict_plus_all_rules", {})
        if udata.get("n_problems", 0) < 200 or m6.get("missed_errors", 1) != 0 or m6.get("false_rejections", 1) != 0:
            findings.append(f"P3f 240-problem benchmark failed: {m6}")
        if not m5:
            findings.append("P3f missing Clifford-vs-AST isolation baseline '5_conventional_ast_dict_plus_all_rules'.")


def gate_p4_evaluation_kits(findings: List[str]) -> None:
    expected_kits = ("hvac_r", "mechanics_structures", "electrical_circuits", "fluid_systems")
    for k in expected_kits:
        kd = ROOT / "evaluation_kit" / k
        for fname in ("README.md", "cases.py", "demo.py", "reference_results.json"):
            if not (kd / fname).is_file():
                findings.append(f"P4 evaluation_kit/{k}/{fname} is missing.")
    cons_path = ROOT / "evaluation_kit" / "consolidated_report.json"
    if not cons_path.is_file():
        findings.append("P4 evaluation_kit/consolidated_report.json is missing.")
        return
    cons = json.loads(cons_path.read_text(encoding="utf-8"))
    tot = cons.get("totals", {})
    if tot.get("missed_errors", 1) != 0 or tot.get("false_rejections", 1) != 0:
        findings.append(f"P4 consolidated evaluation kit has errors: missed={tot.get('missed_errors')}, false_rej={tot.get('false_rejections')}")
    if tot.get("same_unit_role_swaps_caught", 0) < tot.get("same_unit_role_swaps_total", 1) or tot.get("same_unit_role_swaps_total", 0) < 4:
        findings.append(f"P4 same-unit role swaps not fully caught across all 4 kits: {tot}")


def gate_p5_claims_and_traceability(findings: List[str]) -> None:
    banned_overclaims = [
        (r"\bany equation\b", "Unqualified 'any equation' claim — state exact supported algebraic grammar instead."),
        (r"\bzero[- ]hallucination\b", "Broad 'zero hallucination' claim — state exact deterministic scope instead."),
        (r"\beliminates? (?:all )?hallucinations?\b", "Broad hallucination-elimination claim — qualify scope."),
        (r"LLM Alone \(unverified\)", "Do not label deterministic defective fixtures as 'LLM Alone (unverified)'."),
        (r"vortex[- ]lattice|rotorcraft|aeroelasticity", "Cross-coupled personal-repo term found in AReCoS LLC public docs."),
        (r"Authorship & Implementation Disclosure", "Internal AI-disclosure box must NOT appear in public website/README."),
    ]
    for rel in ("docs/index.html", "README.md"):
        p = ROOT / rel
        if not p.is_file():
            findings.append(f"P5 missing {rel}")
            continue
        text = p.read_text(encoding="utf-8")
        for pat, msg in banned_overclaims:
            if re.search(pat, text, flags=re.I):
                findings.append(f"P5 [{rel}] {msg}")
        for tool_tok in ("SymPy 1.14", "Lean", "Pint", "XGrammar", "HRR", "MAP VSA", "0.00e+00", "1.96"):
            if tool_tok not in text:
                findings.append(f"P5 [{rel}] comparison matrix missing required verified entry '{tool_tok}'.")
        for precision_tok in ("444.6", "synthetic", "surrogate", "simulated"):
            if precision_tok not in text.lower():
                findings.append(f"P5 [{rel}] missing claim-precision qualification '{precision_tok}' (routine vs symbolic latency & fixture labeling).")

    # Scan ALL tracked public text files for private internal repository / document names
    private_leak_re = re.compile(
        r"\b(?:VCPM|vaporCompressionPhysicsModels|arecosWebsite|arecosOps|premAnalysis|heatPumpControlSuite|controlPrimer|modelingPdfCommon)\b|repos_Thermal",
        re.I,
    )
    tracked_all = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.splitlines()
    for rel in tracked_all:
        if rel.replace("\\", "/") == "checks/publish_gate.py":
            continue
        if not rel.lower().endswith((".py", ".tex", ".md", ".html")):
            continue
        fp = ROOT / rel
        if fp.is_file():
            m = private_leak_re.search(fp.read_text(encoding="utf-8", errors="replace"))
            if m:
                findings.append(f"P5 [{rel}] Private internal repo/document token '{m.group(0)}' leaked in public file.")

    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    h1_match = re.search(r"<h1[^>]*>(.*?)</h1>", html, flags=re.S | re.I)
    if h1_match and re.search(r"1\.8\s*ms", h1_match.group(1), flags=re.I):
        findings.append("P5 [docs/index.html] hero <h1> must not present unqualified '1.8 ms' headline without routine-vs-symbolic separation.")
    required_links = (
        "benchmarks/hvac_comprehensive_benchmark.py",
        "benchmarks/results/hvac_comprehensive_benchmark.json",
        "benchmarks/algebraic_capacity_and_binding_benchmark.py",
        "benchmarks/results/algebraic_capacity_and_binding.json",
        "benchmarks/llm_internal_structure_ablation.py",
        "benchmarks/results/llm_internal_structure_ablation.json",
        "benchmarks/independent_cross_domain_and_baseline_benchmark.py",
        "benchmarks/results/independent_cross_domain_and_baseline.json",
        "benchmarks/exact_governing_law_benchmark.py",
        "benchmarks/results/exact_governing_law_benchmark.json",
        "benchmarks/unseen_240_benchmark.py",
        "benchmarks/results/unseen_240_benchmark.json",
        "evaluation_kit/hvac_r",
        "evaluation_kit/mechanics_structures",
        "evaluation_kit/electrical_circuits",
        "evaluation_kit/fluid_systems",
        "evaluation_kit/consolidated_report.json",
        "reproduce_benchmarks.py",
        "requirements-benchmarks.lock.txt",
        "benchmarks/blind_external_eval_harness.py",
        "evaluation_kit/blind_external_protocol/PROTOCOL.md",
        "evaluation_kit/blind_external_protocol/PARTNER_EVALUATION_AGREEMENT.md",
    )
    for req in required_links:
        if req not in html:
            findings.append(f"P5 [docs/index.html] missing traceability link to '{req}'.")

    for gate_file in (
        "action.yml",
        ".pre-commit-hooks.yaml",
        "docs/downloads/orthog-physguard-plugin.zip",
        "requirements-benchmarks.lock.txt",
        "reproduce_benchmarks.py",
        "benchmarks/blind_external_eval_harness.py",
        "benchmarks/production_load_benchmark.py",
        "benchmarks/results/production_load_benchmark.json",
        "evaluation_kit/blind_external_protocol/PROTOCOL.md",
        "evaluation_kit/blind_external_protocol/submission_template.json",
        "evaluation_kit/blind_external_protocol/PARTNER_EVALUATION_AGREEMENT.md",
        "evaluation_kit/blind_external_protocol/cohort_validator.py",
        "examples/pre_approval_workflow.py",
        "docs/COMMERCIAL_ROADMAP_AND_PILOTS.md",
        "docs/INDEPENDENT_REPRODUCTION_GUIDE.md",
        "docs/STANDARD_REPO_TEST_CLASS.md",
        "templates/testOrthogPhysGuardGate.m",
    ):
        if not (ROOT / gate_file).is_file():
            findings.append(f"P5 missing required release/reproducibility artifact '{gate_file}'.")


def main() -> int:
    findings: List[str] = []
    gate_p1_browser_demo(findings)
    gate_p2_sdk_dim_before_numeric(findings)
    gate_p3_benchmark_integrity(findings)
    gate_p4_evaluation_kits(findings)
    gate_p5_claims_and_traceability(findings)

    if findings:
        print(f"PRE-PUBLISH GATE FAILED ({len(findings)} finding(s)):")
        for f in findings:
            print("  - " + f)
        return 1
    print("PRE-PUBLISH GATE PASSED: P1 (Browser Demo JS), P2 (SDK Dim-Before-Numeric), P3 (Benchmark Rigor), P4 (4 Domain Kits), P5 (Claims & Traceability).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
