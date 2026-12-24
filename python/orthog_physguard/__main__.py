# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""CLI entry point: ``python -m orthog_physguard verify ...``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, verify_engineering_answer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="orthog-physguard",
        description="Orthog-PhysGuard Engineering Verification CLI (AReCoS LLC)",
    )
    parser.add_argument("--version", action="version", version=f"orthog-physguard {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    v = sub.add_parser("verify", help="Verify an engineering equation with JSON variable definitions")
    v.add_argument("--equation", required=True, help="Algebraic equation, e.g. 'Q_dot = h_conv*A_area*(T1 - T2)'")
    v.add_argument(
        "--vars",
        default=None,
        help="JSON dict mapping symbols to unit strings or {unit, value, description} objects",
    )
    v.add_argument("--vars-file", default=None, help="Path to JSON file containing variable definitions")
    v.add_argument("--assumptions", default="{}", help="Optional JSON dict of physical assumptions")
    v.add_argument("--domain", default="thermo_hvac", help="Domain package (default: thermo_hvac)")
    v.add_argument("--rel-tol", type=float, default=1e-3, help="Relative numerical tolerance")
    v.add_argument("--format", choices=("json", "markdown"), default="markdown", help="Output format")

    args = parser.parse_args(argv)
    if args.cmd != "verify":
        parser.print_help()
        return 0

    if args.vars_file:
        from pathlib import Path
        variables = json.loads(Path(args.vars_file).read_text(encoding="utf-8"))
    elif args.vars:
        variables = json.loads(args.vars)
    else:
        parser.error("Either --vars or --vars-file is required.")
        return 2
    assumptions = json.loads(args.assumptions)
    rep = verify_engineering_answer(
        args.equation,
        variables,
        assumptions=assumptions,
        domain=args.domain,
        rel_tol=args.rel_tol,
    )
    print(rep.to_json() if args.format == "json" else rep.to_markdown())
    return 0 if rep.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
