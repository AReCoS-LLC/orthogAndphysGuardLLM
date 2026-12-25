# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""CLI entry point: ``demo``, ``gate``, ``verify``, ``verify-cert``, ``batch``, ``serve``, and ``mcp``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from . import (
    OrthogonalStructureStore,
    RoleSlotConstraint,
    VariableSpec,
    __version__,
    run_physics_gate,
    verify_batch,
    verify_certificate_file,
    verify_engineering_answer,
)
from .batch import load_custom_rules
from .mcp_server import run_mcp_stdio
from .server import serve_forever


def _run_interactive_demo(cert_out: str | None = None) -> int:
    """Run a 4-case live walkthrough showcasing silent LLM physics bugs caught deterministically."""
    print(f"Orthog-PhysGuard v{__version__} — Live Engineering Verification Walkthrough (AReCoS LLC)")
    print("=" * 78)

    # Case 1: Missing geometric area (W vs W/m^2) -> revised -> VERIFIED
    t0 = time.perf_counter()
    vars1 = {
        "Q_dot": VariableSpec("W", 5000.0, "Heat transfer rate"),
        "h_conv": VariableSpec("W/(m^2*K)", 50.0, "Convective HTC"),
        "A_area": VariableSpec("m^2", 2.0, "Surface area"),
        "T1": VariableSpec("K", 350.0, "Surface temp"),
        "T2": VariableSpec("K", 300.0, "Fluid temp"),
    }
    r1_bad = verify_engineering_answer("Q_dot = h_conv * (T1 - T2)", vars1, domain="thermo_hvac")
    r1_ok = verify_engineering_answer("Q_dot = h_conv * A_area * (T1 - T2)", vars1, domain="thermo_hvac")
    dt1 = (time.perf_counter() - t0) * 1000.0
    print(f"\n[1/4] Missing Geometric Area (thermo_hvac) — {dt1:.2f} ms")
    print(f"  Proposed : Q_dot = h_conv * (T1 - T2)   -> {r1_bad.status}")
    print(f"    dimensions={r1_bad.checks['dimensions'].status}, numerical={r1_bad.checks['numerical'].status} (dim-before-numeric gate)")
    print(f"  Revised  : Q_dot = h_conv * A_area * (T1 - T2) -> {r1_ok.status}")

    # Case 2: Second-Law Carnot Violation (dimensionally & numerically valid, physically impossible!)
    t0 = time.perf_counter()
    vars2 = {
        "COP_c": VariableSpec("1", 8.5, "Cooling COP"),
        "Q_evap": VariableSpec("W", 8500.0, "Evaporator capacity"),
        "W_comp": VariableSpec("W", 1000.0, "Compressor power"),
        "T_evap": VariableSpec("K", 275.0, "Evaporator temp"),
        "T_cond": VariableSpec("K", 315.0, "Condenser temp"),
    }
    r2 = verify_engineering_answer("COP_c = Q_evap / W_comp", vars2, domain="thermo_hvac")
    dt2 = (time.perf_counter() - t0) * 1000.0
    print(f"\n[2/4] 2nd-Law Carnot Ceiling Breach (thermo_hvac) — {dt2:.2f} ms")
    print(f"  Proposed : COP_c = Q_evap / W_comp (8500/1000 = 8.5 vs Carnot 6.875) -> {r2.status}")
    print(f"    dimensions={r2.checks['dimensions'].status}, numerical={r2.checks['numerical'].status}, physical={r2.checks['physical_constraints'].status}")

    # Case 3: Both-Variables-Present Same-Unit Component-Role Swap (Clifford Cl(N,0) + AST)
    t0 = time.perf_counter()
    store = OrthogonalStructureStore(payload_dim=8, seed=2026)
    store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
    store.bind("flange_bolt", "force", "F_bolt", "N", 12000.0)
    store.bind("beam", "length", "L_beam", "m", 2.0)
    store.bind("flange", "lever", "d_bolt", "m", 0.05)
    store.bind("beam_root", "moment", "M_net", "N*m", 24200.0)
    store.build_superposition()
    vars3 = {
        "M_net": VariableSpec("N*m", 24200.0),
        "F_bolt": VariableSpec("N", 12000.0),
        "F_tip": VariableSpec("N", 4000.0),
        "L_beam": VariableSpec("m", 2.0),
        "d_bolt": VariableSpec("m", 0.05),
    }
    r3 = verify_engineering_answer(
        "M_net = F_bolt * L_beam + F_tip * d_bolt",
        vars3,
        domain="mechanics_structures",
        assumptions={"orthogonal_store": store},
        role_slot_constraints=[
            RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length")),
            RoleSlotConstraint("flange_bolt", "force", position="paired_with", partner_role=("flange", "lever")),
        ],
    )
    dt3 = (time.perf_counter() - t0) * 1000.0
    print(f"\n[3/4] Same-Unit Component-Role AST Swap (mechanics_structures) — {dt3:.2f} ms")
    print(f"  Proposed : M_net = F_bolt * L_beam + F_tip * d_bolt (both [N] present!) -> {r3.status}")
    print(f"    dimensions={r3.checks['dimensions'].status}, physical/Cl(N,0)_AST={r3.checks['physical_constraints'].status}")

    # Case 4: Zero-Numeric Stage 5 Symbolic Law Defect (missing rational 1/2 in KE = m*v^2)
    t0 = time.perf_counter()
    vars4 = {"KE": VariableSpec("J"), "m": VariableSpec("kg"), "v": VariableSpec("m/s")}
    r4 = verify_engineering_answer(
        "KE = m * v^2",
        vars4,
        domain="mechanics_structures",
        governing_law="kinetic_energy",
    )
    dt4 = (time.perf_counter() - t0) * 1000.0
    law_chk = r4.checks.get("governing_law")
    law_st = law_chk.status if law_chk else "unverified"
    print(f"\n[4/4] Zero-Numeric Governing Law Missing 1/2 (Stage 5) — {dt4:.2f} ms")
    print(f"  Proposed : KE = m * v^2 (zero numbers; passes [J]==[J]!) -> {r4.status}")
    print(f"    dimensions={r4.checks['dimensions'].status}, governing_law={law_st}")
    if law_chk and law_chk.status == "unverified":
        print("    Tip: install optional SymPy (`pip install sympy`) to enable Stage 5 symbolic law verification.")

    if cert_out:
        cert_html = r1_ok.to_certificate_html(
            variables={k: {"unit": v.unit, "value": v.value, "description": v.description} for k, v in vars1.items()}
        )
        Path(cert_out).write_text(cert_html, encoding="utf-8")
        print(f"\nSaved printable SHA-256 Verification Certificate -> {cert_out}")

    print("\n" + "=" * 78)
    print("Next steps:")
    print("  MCP plugin (Claude / Gemini / Codex) : orthog-physguard mcp")
    print("  HTTP REST API (/v1/verify)           : orthog-physguard serve --port 8080")
    print("  Printable SHA-256 certificate        : orthog-physguard demo --cert-out cert.html")
    all_core_caught = (
        r1_bad.status == "ERROR_DETECTED"
        and r1_ok.status == "VERIFIED"
        and r2.status == "ERROR_DETECTED"
        and r3.status == "ERROR_DETECTED"
    )
    return 0 if all_core_caught else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="orthog-physguard",
        description="Orthog-PhysGuard Engineering Verification CLI, REST Server & MCP Plugin (AReCoS LLC)",
    )
    parser.add_argument("--version", action="version", version=f"orthog-physguard {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    d = sub.add_parser("demo", help="Run a 4-case instant walkthrough catching silent LLM physics bugs")
    d.add_argument("--cert-out", default=None, help="Optional path to export a printable SHA-256 HTML Verification Certificate")

    g = sub.add_parser(
        "gate",
        help="Scan Python, MATLAB, C++, LaTeX, Markdown, or .physguard.json files for inline 'physguard:' equations and gate CI/commits",
    )
    g.add_argument("paths", nargs="+", help="Files or directories to scan recursively")
    g.add_argument("--strict", action="store_true", help="Also fail gate on DIMENSIONALLY_CONSISTENT_UNVERIFIED equations")
    g.add_argument("--custom-rules", default=None, help="Optional path to JSON file of customer-defined rules")
    g.add_argument("--format", choices=("text", "json", "markdown", "sarif"), default="text", help="Output format (use 'sarif' for GitHub Code Scanning)")
    g.add_argument("--out", default=None, help="Optional file path to save the gate report or SARIF file")

    vc = sub.add_parser("verify-cert", help="Cryptographically verify the SHA-256 integrity of a saved HTML Verification Certificate")
    vc.add_argument("cert_file", help="Path to HTML Verification Certificate file")
    vc.add_argument("--format", choices=("text", "json"), default="text")

    v = sub.add_parser("verify", help="Verify an engineering equation with JSON variable definitions")
    v.add_argument("--equation", required=True, help="Algebraic equation, e.g. 'Q_dot = h_conv*A_area*(T1 - T2)'")
    v.add_argument("--vars", default=None, help="JSON dict mapping symbols to unit strings or {unit, value} objects")
    v.add_argument("--vars-file", default=None, help="Path to JSON file containing variable definitions")
    v.add_argument("--assumptions", default="{}", help="Optional JSON dict of physical assumptions")
    v.add_argument("--custom-rules", default=None, help="Optional path to JSON file of customer-defined rules")
    v.add_argument("--domain", default="thermo_hvac", help="Domain package (default: thermo_hvac)")
    v.add_argument("--governing-law", default=None, help="Optional Stage 5 canonical law ID (e.g. 'kinetic_energy', 'bernoulli_steady')")
    v.add_argument("--rel-tol", type=float, default=1e-3, help="Relative numerical tolerance")
    v.add_argument("--format", choices=("json", "markdown", "certificate"), default="markdown", help="Output format")
    v.add_argument("--out", default=None, help="Optional file path to save the reviewable report or HTML certificate")

    b = sub.add_parser("batch", help="Verify a JSON batch file of engineering equations and emit an audit report")
    b.add_argument("--input", required=True, help="Path to JSON list of {id, equation, variables, domain} items")
    b.add_argument("--custom-rules", default=None, help="Optional path to JSON file of customer-defined rules")
    b.add_argument("--format", choices=("json", "markdown"), default="markdown")
    b.add_argument("--out", default=None, help="Optional output file path for audit report")

    s = sub.add_parser("serve", help="Start the standardized HTTP REST API server (/v1/verify, /v1/verify/batch)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)

    sub.add_parser("mcp", help="Run the stdio MCP plugin server for Claude, Gemini (Antigravity/CLI), and Codex")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return _run_interactive_demo(cert_out=args.cert_out)

    if args.cmd == "gate":
        crules = load_custom_rules(args.custom_rules) if args.custom_rules else None
        grep = run_physics_gate(args.paths, strict=args.strict, custom_rules=crules)
        if args.format == "json":
            text = grep.to_json()
        elif args.format == "markdown":
            text = grep.to_markdown()
        elif args.format == "sarif":
            text = grep.to_sarif(tool_version=__version__)
        else:
            text = grep.to_text()
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0 if grep.passed else 2

    if args.cmd == "verify-cert":
        cres = verify_certificate_file(args.cert_file)
        if args.format == "json":
            print(json.dumps(cres.to_dict(), indent=2))
        else:
            tag = "AUTHENTIC" if cres.authentic else "TAMPERED / INVALID"
            print(f"Certificate Integrity: {tag}")
            print(f"  Status   : {cres.status}")
            print(f"  Domain   : {cres.domain}")
            print(f"  Equation : {cres.equation}")
            print(f"  SHA-256  : {cres.sha256_computed}")
            for err in cres.errors:
                print(f"  ERROR    : {err}")
        return 0 if cres.authentic else 2

    if args.cmd == "mcp":
        return run_mcp_stdio()

    if args.cmd == "serve":
        serve_forever(host=args.host, port=args.port)
        return 0

    if args.cmd == "batch":
        items = json.loads(Path(args.input).read_text(encoding="utf-8"))
        crules = load_custom_rules(args.custom_rules) if args.custom_rules else None
        brep = verify_batch(items, custom_rules=crules)
        text = brep.to_json() if args.format == "json" else brep.to_markdown()
        if args.out:
            brep.save_report(args.out, fmt=args.format)
        print(text)
        return 0 if brep.counts.get("ERROR_DETECTED", 0) == 0 else 2

    if args.cmd != "verify":
        parser.print_help()
        return 0

    if args.vars_file:
        variables = json.loads(Path(args.vars_file).read_text(encoding="utf-8"))
    elif args.vars:
        variables = json.loads(args.vars)
    else:
        parser.error("Either --vars or --vars-file is required.")
        return 2
    assumptions = json.loads(args.assumptions)
    crules = load_custom_rules(args.custom_rules) if args.custom_rules else None
    rep = verify_engineering_answer(
        args.equation,
        variables,
        assumptions=assumptions,
        domain=args.domain,
        rel_tol=args.rel_tol,
        custom_rules=crules,
        governing_law=args.governing_law,
    )
    if args.format == "json":
        text = rep.to_json()
    elif args.format == "certificate":
        text = rep.to_certificate_html(variables=variables)
    else:
        text = rep.to_markdown()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if rep.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
