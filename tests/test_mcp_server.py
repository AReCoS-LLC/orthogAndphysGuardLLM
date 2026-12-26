# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""End-to-end tests for the zero-dependency Orthog-PhysGuard MCP plugin server & manifests."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard.mcp_server import MCP_TOOLS, handle_mcp_message, run_mcp_stdio


class TestMCPPluginServer(unittest.TestCase):
    def test_initialize_and_tools_list(self) -> None:
        init_resp = handle_mcp_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
        )
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "orthog-physguard")
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")

        # Notification produces no response
        self.assertIsNone(handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        list_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "verify_engineering_equation",
                "verify_governing_law",
                "verify_role_bindings",
                "verify_engineering_batch",
                "verify_equation_chain",
                "verify_code_or_document",
                "list_domains_and_units",
                "lookup_governing_law",
                "lookup_unit_or_constant",
                "sync_knowledge_sources",
            },
        )
        self.assertEqual(len(MCP_TOOLS), 10)

    def test_verify_equation_catches_missing_area_and_accepts_revision(self) -> None:
        bad = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "verify_engineering_equation",
                    "arguments": {
                        "equation": "Q_dot = h_conv * (T1 - T2)",
                        "variables": {
                            "Q_dot": {"unit": "W", "value": 5000.0},
                            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                            "T1": {"unit": "K", "value": 350.0},
                            "T2": {"unit": "K", "value": 300.0},
                        },
                        "domain": "thermo_hvac",
                    },
                },
            }
        )
        assert bad is not None
        sc = bad["result"]["structuredContent"]
        self.assertFalse(bad["result"]["isError"])
        self.assertEqual(sc["status"], "ERROR_DETECTED")
        self.assertEqual(sc["checks"]["dimensions"]["status"], "failed")
        self.assertEqual(sc["checks"]["numerical"]["status"], "unverified")

        good = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "verify_engineering_equation",
                    "arguments": {
                        "equation": "Q_dot = h_conv * A_area * (T1 - T2)",
                        "variables": {
                            "Q_dot": {"unit": "W", "value": 5000.0},
                            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
                            "A_area": {"unit": "m^2", "value": 2.0},
                            "T1": {"unit": "K", "value": 350.0},
                            "T2": {"unit": "K", "value": 300.0},
                        },
                        "domain": "thermo_hvac",
                    },
                },
            }
        )
        assert good is not None
        self.assertEqual(good["result"]["structuredContent"]["status"], "VERIFIED")

    def test_verify_role_bindings_catches_same_unit_ast_swap(self) -> None:
        resp = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "verify_role_bindings",
                    "arguments": {
                        "equation": "M_wall = F_bolt * L_beam + F_tip * d_bolt",
                        "bindings": [
                            {"component": "beam_tip", "role": "force", "symbol": "F_tip", "unit": "N", "value_si": 4000.0},
                            {"component": "flange_bolt", "role": "force", "symbol": "F_bolt", "unit": "N", "value_si": 12000.0},
                            {"component": "beam", "role": "length", "symbol": "L_beam", "unit": "m", "value_si": 2.0},
                            {"component": "flange", "role": "lever", "symbol": "d_bolt", "unit": "m", "value_si": 0.1},
                            {"component": "beam_root", "role": "moment", "symbol": "M_wall", "unit": "N*m", "value_si": 8000.0},
                        ],
                        "role_slot_constraints": [
                            {"component": "beam_tip", "role": "force", "position": "paired_with", "partner_role": ["beam", "length"]}
                        ],
                    },
                },
            }
        )
        assert resp is not None
        sc = resp["result"]["structuredContent"]
        self.assertEqual(sc["status"], "ERROR_DETECTED")
        self.assertEqual(sc["verification_scope"], "full_ast_role_tree")
        self.assertTrue(sc["ast_positions_verified"])
        self.assertLess(sc["max_clifford_l2_error"], 1e-12)
        self.assertTrue(len(sc["errors"]) >= 1)

    def test_verify_role_bindings_never_emits_unrestricted_verified_without_constraints(self) -> None:
        bindings = [
            {"component": "beam_tip", "role": "force", "symbol": "F_tip", "unit": "N", "value_si": 4000.0},
            {"component": "flange_bolt", "role": "force", "symbol": "F_bolt", "unit": "N", "value_si": 12000.0},
            {"component": "beam", "role": "length", "symbol": "L_beam", "unit": "m", "value_si": 2.0},
            {"component": "beam_root", "role": "moment", "symbol": "M_wall", "unit": "N*m", "value_si": 8000.0},
        ]
        # 1. No role_slot_constraints and no required_roles -> MUST report PARTIAL_VERIFICATION (never VERIFIED)
        no_spec = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "verify_role_bindings",
                    "arguments": {
                        "equation": "M_wall = F_tip * L_beam + F_bolt * L_beam",
                        "bindings": bindings,
                    },
                },
            }
        )
        assert no_spec is not None
        sc1 = no_spec["result"]["structuredContent"]
        self.assertEqual(sc1["status"], "PARTIAL_VERIFICATION")
        self.assertFalse(sc1["passed"])
        self.assertFalse(sc1["ast_positions_verified"])
        self.assertEqual(sc1["verification_scope"], "unspecified_role_requirements")
        self.assertTrue(len(sc1["unverified_aspects"]) >= 1)

        # 2. required_roles presence-only -> MUST report PARTIAL_VERIFICATION (never VERIFIED)
        req_only = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "verify_role_bindings",
                    "arguments": {
                        "equation": "M_wall = F_tip * L_beam",
                        "bindings": bindings,
                        "required_roles": [["beam_tip", "force"], ["beam", "length"]],
                    },
                },
            }
        )
        assert req_only is not None
        sc2 = req_only["result"]["structuredContent"]
        self.assertEqual(sc2["status"], "PARTIAL_VERIFICATION")
        self.assertFalse(sc2["passed"])
        self.assertEqual(sc2["verification_scope"], "required_roles_presence_only")

        # 3. Full AST role_slot_constraints passing -> VERIFIED
        full_ok = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {
                    "name": "verify_role_bindings",
                    "arguments": {
                        "equation": "M_wall = F_tip * L_beam",
                        "bindings": bindings,
                        "role_slot_constraints": [
                            {"component": "beam_root", "role": "moment", "position": "lhs"},
                            {"component": "beam_tip", "role": "force", "position": "paired_with", "partner_role": ["beam", "length"]},
                        ],
                    },
                },
            }
        )
        assert full_ok is not None
        sc3 = full_ok["result"]["structuredContent"]
        self.assertEqual(sc3["status"], "VERIFIED")
        self.assertTrue(sc3["passed"])
        self.assertTrue(sc3["ast_positions_verified"])
        self.assertEqual(sc3["verification_scope"], "full_ast_role_tree")

    def test_stdio_framing_jsonl_and_content_length_and_subprocess(self) -> None:
        # 1. Fast in-memory stream test for BOTH newline-delimited JSON-RPC and Content-Length framing
        req_lines = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_domains_and_units", "arguments": {}}}) + "\n"
        ).encode("utf-8")
        out_buf = io.BytesIO()
        rc = run_mcp_stdio(io.BytesIO(req_lines), out_buf)
        self.assertEqual(rc, 0)
        out_lines = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").strip().splitlines() if line.strip()]
        self.assertEqual(len(out_lines), 2)
        self.assertEqual(out_lines[0]["id"], 1)
        domains = out_lines[1]["result"]["structuredContent"]["domains"]
        for req_dom in ("thermo_hvac", "mechanics_structures", "electrical_circuits", "fluid_systems"):
            self.assertIn(req_dom, domains)

        # Content-Length framed JSON-RPC compatibility
        body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
        framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        out_buf2 = io.BytesIO()
        rc2 = run_mcp_stdio(io.BytesIO(framed), out_buf2)
        self.assertEqual(rc2, 0)
        self.assertIn(b"Content-Length:", out_buf2.getvalue())
        self.assertIn(b'"id":9', out_buf2.getvalue())

        # 2. Real CLI subprocess roundtrip (`python -m orthog_physguard mcp`)
        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(PY_SRC) + (__import__("os").pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-m", "orthog_physguard", "mcp"],
            input=req_lines,
            capture_output=True,
            env=env,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr.decode("utf-8", errors="replace"))
        sub_lines = [json.loads(line) for line in proc.stdout.decode("utf-8").strip().splitlines() if line.strip()]
        self.assertEqual(len(sub_lines), 2)
        self.assertEqual(sub_lines[1]["id"], 2)

    def test_plugin_bundle_manifests_valid(self) -> None:
        pdir = ROOT / "plugins" / "orthog-physguard"
        manifest = json.loads((pdir / "plugin.json").read_text(encoding="utf-8"))
        allowed_keys = {
            "name", "displayName", "version", "description", "author",
            "homepage", "repository", "logo", "suggestedPrompts", "disabled",
        }
        self.assertTrue(set(manifest.keys()).issubset(allowed_keys))
        self.assertEqual(manifest["name"], "orthog-physguard")
        self.assertTrue((pdir / manifest["logo"]).is_file())
        self.assertTrue((pdir / "skills" / "verify-engineering" / "SKILL.md").is_file())
        self.assertTrue((pdir / "rules" / "AGENTS.md").is_file())
        mcp_cfg = json.loads((pdir / "mcp_config.json").read_text(encoding="utf-8"))
        self.assertIn("orthog-physguard", mcp_cfg["mcpServers"])
        # Client snippets
        for rel in ("clients/claude_desktop_config.json", "clients/gemini_cli_settings.json", "clients/codex_config.toml"):
            self.assertTrue((pdir / rel).is_file(), f"Missing {rel}")

    def test_verify_governing_law_tool_and_equation_stage5(self) -> None:
        bad_law = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 30,
                "method": "tools/call",
                "params": {
                    "name": "verify_governing_law",
                    "arguments": {
                        "equation": "KE = m * v^2",
                        "law_id": "kinetic_energy",
                    },
                },
            }
        )
        assert bad_law is not None
        sc_bad = bad_law["result"]["structuredContent"]
        self.assertFalse(bad_law["result"]["isError"])
        self.assertEqual(sc_bad["status"], "failed")
        self.assertEqual(sc_bad["defect_type"], "constant_factor")

        good_law = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "verify_governing_law",
                    "arguments": {
                        "equation": "2 * KE = m * v^2",
                        "law_id": "kinetic_energy",
                    },
                },
            }
        )
        assert good_law is not None
        sc_good = good_law["result"]["structuredContent"]
        self.assertEqual(sc_good["status"], "passed")
        self.assertTrue(sc_good["algebraically_equivalent"])

        eq_stage5 = handle_mcp_message(
            {
                "jsonrpc": "2.0",
                "id": 32,
                "method": "tools/call",
                "params": {
                    "name": "verify_engineering_equation",
                    "arguments": {
                        "equation": "Q_dot = h_conv * A_area * (T1 + T2)",
                        "variables": {
                            "Q_dot": "W",
                            "h_conv": "W/(m^2*K)",
                            "A_area": "m^2",
                            "T1": "K",
                            "T2": "K",
                        },
                        "domain": "thermo_hvac",
                        "governing_law": "newton_cooling",
                    },
                },
            }
        )
        assert eq_stage5 is not None
        sc5 = eq_stage5["result"]["structuredContent"]
        self.assertEqual(sc5["status"], "ERROR_DETECTED")
        self.assertEqual(sc5["checks"]["dimensions"]["status"], "passed")
        self.assertEqual(sc5["checks"]["governing_law"]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
