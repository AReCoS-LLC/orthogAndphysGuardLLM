# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""CLI entry point: ``verify``, ``batch``, and ``serve``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__, verify_batch, verify_engineering_answer
from .batch import load_custom_rules
from .mcp_server import run_mcp_stdio
from .server import serve_forever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="orthog-physguard",
        description="Orthog-PhysGuard Engineering Verification CLI, REST Server & MCP Plugin (AReCoS LLC)",
    )
    parser.add_argument("--version", action="version", version=f"orthog-physguard {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    v = sub.add_parser("verify", help="Verify an engineering equation with JSON variable definitions")
    v.add_argument("--equation", required=True, help="Algebraic equation, e.g. 'Q_dot = h_conv*A_area*(T1 - T2)'")
    v.add_argument("--vars", default=None, help="JSON dict mapping symbols to unit strings or {unit, value} objects")
    v.add_argument("--vars-file", default=None, help="Path to JSON file containing variable definitions")
    v.add_argument("--assumptions", default="{}", help="Optional JSON dict of physical assumptions")
    v.add_argument("--custom-rules", default=None, help="Optional path to JSON file of customer-defined rules")
    v.add_argument("--domain", default="thermo_hvac", help="Domain package (default: thermo_hvac)")
    v.add_argument("--rel-tol", type=float, default=1e-3, help="Relative numerical tolerance")
    v.add_argument("--format", choices=("json", "markdown"), default="markdown", help="Output format")
    v.add_argument("--out", default=None, help="Optional file path to save the reviewable report")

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
    )
    text = rep.to_json() if args.format == "json" else rep.to_markdown()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if rep.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
