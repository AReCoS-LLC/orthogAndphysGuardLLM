# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Standard Drop-In Repository Test Class for Orthog-PhysGuard.

Drop a 6-line test file into any Python engineering repository to enforce
deterministic 7D SI dimensional, unit-scale, domain-physics, AST component-role,
and governing-law verification as part of standard ``unittest`` or ``pytest`` runs:

    from pathlib import Path
    from orthog_physguard.testing import OrthogPhysGuardTestCase

    class TestRepoPhysics(OrthogPhysGuardTestCase):
        REPO_ROOT = Path(__file__).resolve().parent.parent
        TARGET_PATHS = ("src", "docs", "paper")
        STRICT = False
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Type, Union
import unittest

from .domains import RULESET_VERSION, get_ruleset_manifest
from .gate import GateReport, run_physics_gate
from .mcp_server import MCP_TOOLS, handle_mcp_message
from .verifier import VerificationReport, verify_engineering_answer


def assert_physics_verified(
    equation: str,
    variables: Mapping[str, Any],
    *,
    domain: str = "thermo_hvac",
    assumptions: Optional[Mapping[str, Any]] = None,
    governing_law: Optional[str] = None,
    law_symbol_map: Optional[Mapping[str, str]] = None,
    role_slot_constraints: Optional[Sequence[Any]] = None,
    unit_convention: str = "numeric_value",
    allow_external_lookup: bool = False,
    allow_unverified_numeric: bool = False,
) -> VerificationReport:
    """Assert that an engineering equation passes Orthog-PhysGuard verification."""
    rep = verify_engineering_answer(
        equation,
        variables,
        domain=domain,
        assumptions=assumptions,
        governing_law=governing_law,
        law_symbol_map=law_symbol_map,
        role_slot_constraints=role_slot_constraints,
        unit_convention=unit_convention,
        allow_external_lookup=allow_external_lookup,
    )
    allowed = ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED") if allow_unverified_numeric else ("VERIFIED",)
    if rep.status not in allowed:
        errs = "; ".join(rep.detected_errors) if rep.detected_errors else rep.explanation
        raise AssertionError(
            f"Orthog-PhysGuard verification failed for `{equation}` (domain={domain}): "
            f"status={rep.status} — {errs}"
        )
    return rep


class OrthogPhysGuardTestCase(unittest.TestCase):
    """Reusable standard unittest base class for repository-wide physics gating.

    Subclass in any repository's ``tests/`` directory and override ``REPO_ROOT``,
    ``TARGET_PATHS``, ``STRICT``, ``ALLOW_ZERO_ANNOTATIONS``, or ``CHECK_MCP_CONTRACT``.
    """

    REPO_ROOT: Optional[Path] = None
    TARGET_PATHS: Sequence[Union[str, Path]] = (".",)
    STRICT: bool = False
    ALLOW_ZERO_ANNOTATIONS: bool = True
    CHECK_MCP_CONTRACT: bool = True

    def setUp(self) -> None:
        if type(self) is OrthogPhysGuardTestCase:
            self.skipTest("Abstract OrthogPhysGuardTestCase base class; subclass to test a repository.")

    def _resolved_targets(self) -> Tuple[Path, ...]:
        base = Path(self.REPO_ROOT) if self.REPO_ROOT is not None else Path.cwd()
        resolved = []
        for raw in self.TARGET_PATHS:
            p = Path(raw)
            full = p if p.is_absolute() else (base / p)
            if full.exists():
                resolved.append(full)
        return tuple(resolved)

    def test_physguard_ruleset_and_dim_before_numeric_invariant(self) -> None:
        """Verify versioned ruleset integrity and the core dimensional-before-numerical gate."""
        manifest = get_ruleset_manifest()
        self.assertEqual(manifest["ruleset_version"], RULESET_VERSION)
        self.assertEqual(len(manifest["ruleset_sha256"]), 64)
        self.assertGreaterEqual(manifest["domains_count"], 4)
        self.assertGreaterEqual(manifest["governing_laws_count"], 72)

        # Core invariant self-check: incompatible units must fail Stage 2 and skip Stage 3
        bad = verify_engineering_answer(
            "Q_dot = h_conv * (T1 - T2)",
            {
                "Q_dot": {"unit": "W", "value": 5000.0},
                "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                "T1": {"unit": "K", "value": 350.0},
                "T2": {"unit": "K", "value": 300.0},
            },
            domain="thermo_hvac",
        )
        self.assertEqual(bad.status, "ERROR_DETECTED")
        self.assertEqual(bad.checks["dimensions"].status, "failed")
        self.assertEqual(bad.checks["numerical"].status, "unverified")

    def test_physguard_repository_annotated_equations(self) -> None:
        """Scan configured repository paths and fail on any blocking `physguard:` defect."""
        targets = self._resolved_targets()
        if not targets:
            self.skipTest("No configured TARGET_PATHS exist in this repository.")
        report: GateReport = run_physics_gate(targets, strict=self.STRICT)
        if not self.ALLOW_ZERO_ANNOTATIONS:
            self.assertGreater(
                len(report.findings),
                0,
                f"Expected at least one inline `physguard:` annotation under {targets}.",
            )
        if not report.passed:
            self.fail(report.to_text())

    def test_physguard_mcp_plugin_contract(self) -> None:
        """Verify all 10 Orthog-PhysGuard MCP plugin tools answer JSON-RPC 2.0 cleanly."""
        if not self.CHECK_MCP_CONTRACT:
            self.skipTest("CHECK_MCP_CONTRACT disabled on this subclass.")
        init_r = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_r)
        list_r = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = [t["name"] for t in list_r["result"]["tools"]]  # type: ignore[index]
        self.assertEqual(len(tools), len(MCP_TOOLS))
        self.assertIn("verify_engineering_equation", tools)
        self.assertIn("verify_governing_law", tools)
        self.assertIn("verify_role_bindings", tools)
        self.assertIn("verify_code_or_document", tools)
        self.assertIn("verify_equation_chain", tools)
        # Ensure verify_engineering_equation schema avoids strict enum restrictions that break some MCP clients
        eq_schema = next(t["inputSchema"] for t in list_r["result"]["tools"] if t["name"] == "verify_engineering_equation")  # type: ignore[index]
        self.assertNotIn("enum", eq_schema["properties"]["domain"])


def make_repo_physics_test_case(
    repo_root: Union[str, Path],
    target_paths: Sequence[Union[str, Path]] = (".",),
    *,
    strict: bool = False,
    allow_zero_annotations: bool = True,
    check_mcp_contract: bool = True,
    class_name: str = "TestRepoPhysicsGate",
) -> Type[OrthogPhysGuardTestCase]:
    """Dynamically build a ready-to-discover ``OrthogPhysGuardTestCase`` subclass."""
    return type(
        class_name,
        (OrthogPhysGuardTestCase,),
        {
            "REPO_ROOT": Path(repo_root),
            "TARGET_PATHS": tuple(target_paths),
            "STRICT": strict,
            "ALLOW_ZERO_ANNOTATIONS": allow_zero_annotations,
            "CHECK_MCP_CONTRACT": check_mcp_contract,
        },
    )


__all__ = [
    "OrthogPhysGuardTestCase",
    "assert_physics_verified",
    "make_repo_physics_test_case",
]
