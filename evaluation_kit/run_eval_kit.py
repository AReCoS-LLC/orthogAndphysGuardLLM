#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Turnkey Evaluation Kit Runner for Prospective Engineering Teams."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import verify_engineering_answer


def main() -> int:
    workloads_path = Path(__file__).resolve().parent / "sample_workloads.json"
    workloads = json.loads(workloads_path.read_text(encoding="utf-8"))

    passed = 0
    print("=" * 84)
    print("Orthog-PhysGuard Buyer Evaluation Kit — Sample Workloads")
    print("=" * 84)
    for w in workloads:
        rep = verify_engineering_answer(
            w["equation"],
            w["variables"],
            assumptions=w.get("assumptions", {}),
        )
        ok = rep.status == w["expected_status"]
        passed += int(ok)
        stages = ", ".join(f"{k}={v.status}" for k, v in rep.checks.items())
        print(f"[{w['id']}] {'PASS' if ok else 'FAIL'} | {w['name']}")
        print(f"  Equation : {w['equation']}")
        print(f"  Expected : {w['expected_status']} | Got: {rep.status} ({rep.latency_ms:.3f} ms)")
        print(f"  Stages   : {stages}")
        if rep.detected_errors:
            print(f"  Errors   : {rep.detected_errors[0]}")
        elif rep.unverified_aspects:
            print(f"  Unverif. : {rep.unverified_aspects[0]}")
        print()

    print(f"Evaluation Kit Result: {passed}/{len(workloads)} workloads matched expected outcomes.")
    return 0 if passed == len(workloads) else 1


if __name__ == "__main__":
    raise SystemExit(main())
