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
from .sources import get_default_hub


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
    v.add_argument("--governing-law", default=None, help="Optional Stage 5 canonical law ID or external law query")
    v.add_argument("--allow-external-lookup", action="store_true", help="Resolve un-hardcoded units (UCUM/QUDT) and laws (Wikidata/TheorIA) on demand")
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

    ll = sub.add_parser("lookup-law", help="Look up any physics/engineering equation across curated core, Wikidata, and TheorIA")
    ll.add_argument("query", help="Law name, slug, or Wikidata QID (e.g. \"Coulomb's law\", Q83152, \"Snell's law\")")
    ll.add_argument("--online", action="store_true", help="Allow live HTTPS lookup if not already cached locally")
    ll.add_argument("--format", choices=("text", "json"), default="text")

    lu = sub.add_parser("lookup-unit", help="Look up any physical unit (BIPM SI, UCUM, QUDT) or NIST CODATA 2022 constant")
    lu.add_argument("query", help="Unit expression or physical constant name/alias (e.g. 'nm', '[Btu_IT]/h', 'DARCY', 'sigma_SB')")
    lu.add_argument("--online", action="store_true", help="Sync UCUM/QUDT/CODATA live if not cached locally")
    lu.add_argument("--format", choices=("text", "json"), default="text")

    sy = sub.add_parser("sync-sources", help="Download & SHA-256 cache authoritative standards (NIST CODATA 2022, UCUM v2.3, QUDT) or load custom packs")
    sy.add_argument("--sources", default="codata,ucum,qudt", help="Comma-separated standard sources: codata,ucum,qudt")
    sy.add_argument("--pack", action="append", default=[], help="Optional local JSON file path or HTTPS URL for a custom unit/law pack")
    sy.add_argument("--format", choices=("text", "json"), default="text")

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

    if args.cmd == "lookup-law":
        hub = get_default_hub()
        cand = hub.lookup_law(args.query, allow_online=args.online)
        if args.format == "json":
            print(json.dumps({"query": args.query, "found": cand is not None, "law": None if cand is None else cand.to_dict()}, indent=2))
        elif cand is None:
            print(f"Law not found: '{args.query}' (tip: pass --online to query Wikidata/TheorIA live).")
            return 2
        else:
            print(f"{cand.name} [{cand.source}:{cand.qid}]")
            print(f"  Domain     : {cand.domain}")
            print(f"  Equation   : {cand.canonical_equation}")
            if cand.alternate_equations:
                print(f"  Alternates : {len(cand.alternate_equations)} pairwise relation(s)")
            print(f"  Trust Tier : {cand.trust_tier} (7D SI self-check: {cand.dimensional_self_check})")
            if cand.source_url:
                print(f"  Source URL : {cand.source_url}")
            if cand.canonical_symbols:
                print(f"  Symbols    : {cand.canonical_symbols}")
        return 0 if cand is not None else 2

    if args.cmd == "lookup-unit":
        hub = get_default_hub()
        res = hub.lookup_unit_or_constant(args.query, allow_online=args.online)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        elif not res["found"]:
            msg = res.get("unit_error") or f"Unit or constant not found: '{args.query}'."
            print(msg)
            return 2
        else:
            if res["unit"]:
                u = res["unit"]
                print(f"Unit: {u['symbol']} [{u['source']}:{u['source_id']}]")
                print(f"  7D SI Dims : {u['dims']}  |  SI Scale: {u['si_scale']:.12g}")
                if u.get("name"):
                    print(f"  Name       : {u['name']}")
                if u.get("source_url"):
                    print(f"  Source URL : {u['source_url']}")
            if res["constant"]:
                c = res["constant"]
                print(f"Constant: {c['name']} [{c['source']}]")
                print(f"  Value      : {c['value']:.12g} {c['unit']}  (exact={c['exact']}, unc={c['uncertainty']})")
                print(f"  7D SI Dims : {c['dims']}  |  SI Value: {c['si_value']:.12g}")
                if c.get("aliases"):
                    print(f"  Aliases    : {', '.join(c['aliases'])}")
        return 0 if res["found"] else 2

    if args.cmd == "sync-sources":
        hub = get_default_hub()
        src_list = [s.strip() for s in args.sources.split(",") if s.strip()]
        res = hub.sync_sources(src_list, custom_packs=args.pack)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            print(f"Orthog-PhysGuard Knowledge Cache: {res['cache_dir']}")
            for k, v in res["synced"].items():
                print(f"  [OK] {k}: {v}")
            for p in res["custom_packs"]:
                print(f"  [PACK] {p['pack_name']}: {p['units_loaded']} unit(s), {p['laws_loaded']} law(s)")
            for k, e in res["errors"].items():
                print(f"  [ERR] {k}: {e}")
        return 0 if not res["errors"] else 2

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
        allow_external_lookup=args.allow_external_lookup,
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
