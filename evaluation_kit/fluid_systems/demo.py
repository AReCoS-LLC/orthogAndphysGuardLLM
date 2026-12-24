#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Runnable Evaluation Kit Demo: Fluid Systems (Pump-and-Pipe Network)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from evaluation_kit.fluid_systems.cases import build_fluid_kit
from evaluation_kit.kit_common import evaluate_domain_kit, print_kit_summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Fluid Systems Evaluation Kit")
    ap.add_argument("--live-llm", action="store_true", help="Run optional real-LLM workflow (no reference answers given)")
    ap.add_argument("--model", type=str, default=None)
    args = ap.parse_args()

    store, cases = build_fluid_kit()
    rep = evaluate_domain_kit(
        kit_id="fluid_systems",
        domain="fluid_systems",
        title="Fluid Systems (Pump-and-Pipe Network with Darcy-Weisbach Losses)",
        store=store,
        cases=cases,
        save_path=Path(__file__).resolve().parent / "reference_results.json",
        live_llm=args.live_llm,
        llm_model=args.model,
    )
    print_kit_summary(rep)
    s = rep["summary"]
    return 0 if (s["missed_errors"] == 0 and s["false_rejections"] == 0 and s["exact_status_match"] == s["n_cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
