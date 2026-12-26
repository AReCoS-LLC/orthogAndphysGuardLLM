#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Flagship Customer Workflow (Milestone 1): Pre-Approval Gate for AI-Generated Engineering Calculations.

Demonstrates the complete pre-approval workflow before a lead engineer / P.E.
signs off on an AI-drafted calculation package:
  1. Receive candidate AI calculation + extracted variable/unit/role context
  2. Audit context completeness & enforce versioned deterministic 5-stage checks
  3. Feed structured first-principles diagnostics back for bounded revision
  4. Issue a tamper-evident SHA-256 Pre-Approval Verification Certificate (or
     escalate as UNRESOLVED — never silently approving unverified math!)

Run:
    python examples/pre_approval_workflow.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    OrthogonalStructureStore,
    RoleSlotConstraint,
    get_ruleset_manifest,
    verify_certificate_html,
    verify_engineering_answer,
)


def run_pre_approval_gate(
    calculation_id: str,
    candidate_equations: List[str],
    *,
    domain: str,
    variables: Dict[str, Any],
    assumptions: Dict[str, Any] | None = None,
    role_bindings: List[Dict[str, Any]] | None = None,
    role_slot_constraints: List[Dict[str, Any]] | None = None,
    governing_law: str | None = None,
    cert_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run bounded pre-approval verification over candidate AI revisions."""
    assump = dict(assumptions or {})
    constraints = None
    if role_bindings:
        store = OrthogonalStructureStore()
        for b in role_bindings:
            store.bind(b["component"], b["role"], b["symbol"], b["unit"], b.get("value_si"))
        store.build_superposition()
        assump["orthogonal_store"] = store
    if role_slot_constraints:
        constraints = [
            RoleSlotConstraint(
                c["component"],
                c["role"],
                position=c.get("position", "any"),
                partner_role=tuple(c["partner_role"]) if c.get("partner_role") else None,
            )
            for c in role_slot_constraints
        ]

    attempts = []
    final_rep = None
    for idx, eq in enumerate(candidate_equations):
        rep = verify_engineering_answer(
            eq,
            variables,
            domain=domain,
            assumptions=assump if assump else None,
            role_slot_constraints=constraints,
            governing_law=governing_law,
        )
        final_rep = rep
        attempts.append({
            "attempt": idx + 1,
            "equation": eq,
            "status": rep.status,
            "errors": list(rep.detected_errors),
            "missing_context": list(rep.missing_context),
            "latency_ms": round(rep.latency_ms, 3),
        })
        if rep.status == "VERIFIED":
            break

    assert final_rep is not None
    cert_html = final_rep.to_certificate_html(variables=variables, component_bindings=role_bindings)
    cert_check = verify_certificate_html(cert_html)
    cert_path = None
    if cert_dir is not None:
        cert_dir.mkdir(parents=True, exist_ok=True)
        cert_path = str(cert_dir / f"{calculation_id}_certificate.html")
        Path(cert_path).write_text(cert_html, encoding="utf-8")

    return {
        "calculation_id": calculation_id,
        "approval_gate_decision": "READY_FOR_ENGINEER_SIGNOFF" if final_rep.status == "VERIFIED" else "BLOCKED_ESCALATE_TO_ENGINEER",
        "final_status": final_rep.status,
        "ruleset_version": final_rep.ruleset_version,
        "ruleset_sha256_prefix": final_rep.ruleset_sha256[:12],
        "attempts_used": len(attempts),
        "certificate_sha256_valid": cert_check.authentic,
        "certificate_sha256_prefix": (cert_check.sha256_expected or "")[:16].upper(),
        "certificate_path": cert_path,
        "attempts": attempts,
    }


def main() -> int:
    manifest = get_ruleset_manifest()
    print(f"Flagship Pre-Approval Gate — Ruleset {manifest['ruleset_version']} ({manifest['ruleset_sha256'][:12]})")

    pkg = [
        run_pre_approval_gate(
            "CALC-HVAC-001",
            [
                "Q_dot = h_conv * (T1 - T2)",          # AI draft 1: missing surface area
                "Q_dot = h_conv * A_area * (T1 - T2)", # AI revision 2: fixed
            ],
            domain="thermo_hvac",
            variables={
                "Q_dot": {"unit": "W", "value": 5000.0},
                "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                "A_area": {"unit": "m^2", "value": 2.0},
                "T1": {"unit": "K", "value": 350.0},
                "T2": {"unit": "K", "value": 300.0},
            },
            governing_law="newton_cooling",
        ),
        run_pre_approval_gate(
            "CALC-MECH-002",
            [
                "M_net = F_bolt * L_beam + F_tip * d_bolt",  # AI draft 1: same-unit [N] swap
                "M_net = F_tip * L_beam + F_bolt * d_bolt",  # AI revision 2: fixed
            ],
            domain="mechanics_structures",
            variables={
                "M_net": {"unit": "N*m", "value": 8600.0},
                "F_tip": {"unit": "N", "value": 4000.0},
                "L_beam": {"unit": "m", "value": 2.0},
                "F_bolt": {"unit": "N", "value": 12000.0},
                "d_bolt": {"unit": "m", "value": 0.05},
            },
            role_bindings=[
                {"component": "beam_tip", "role": "force", "symbol": "F_tip", "unit": "N", "value_si": 4000.0},
                {"component": "flange_bolt", "role": "force", "symbol": "F_bolt", "unit": "N", "value_si": 12000.0},
                {"component": "beam", "role": "length", "symbol": "L_beam", "unit": "m", "value_si": 2.0},
                {"component": "flange", "role": "lever", "symbol": "d_bolt", "unit": "m", "value_si": 0.05},
            ],
            role_slot_constraints=[
                {"component": "beam_tip", "role": "force", "position": "paired_with", "partner_role": ["beam", "length"]},
                {"component": "flange_bolt", "role": "force", "position": "paired_with", "partner_role": ["flange", "lever"]},
            ],
        ),
    ]
    print(json.dumps(pkg, indent=2))
    assert all(item["approval_gate_decision"] == "READY_FOR_ENGINEER_SIGNOFF" and item["certificate_sha256_valid"] for item in pkg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
