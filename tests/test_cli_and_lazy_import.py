#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for zero-dependency lazy imports, CLI demo/certificate flags, and live benchmark schema."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard.__main__ import main as cli_main


class TestLazyImportAndCLI(unittest.TestCase):
    def _env_with_pythonpath(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PY_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        return env

    def test_import_orthog_physguard_never_eagerly_loads_heavy_libs(self) -> None:
        code = (
            "import json, sys; import orthog_physguard; "
            "print(json.dumps({m: (m in sys.modules) for m in ('torch', 'sympy', 'CoolProp', 'numpy')}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=self._env_with_pythonpath(),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        loaded = json.loads(proc.stdout.strip())
        for mod, is_loaded in loaded.items():
            self.assertFalse(is_loaded, f"Heavy optional dependency {mod!r} must NOT be imported eagerly.")

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
    def test_lazy_torch_exports_resolve_cleanly(self) -> None:
        import orthog_physguard as opg

        self.assertIn("CayleyCliffordRotor", dir(opg))
        self.assertIn("RecursiveOrthogonalSubspaceModule", dir(opg))
        rotor_cls = opg.CayleyCliffordRotor
        self.assertEqual(rotor_cls.__name__, "CayleyCliffordRotor")

    def test_cli_demo_and_certificate_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cert_path = Path(tmp) / "demo_cert.html"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["demo", "--cert-out", str(cert_path)])
            out = buf.getvalue()
            self.assertEqual(rc, 0, msg=out)
            self.assertIn("ERROR_DETECTED", out)
            self.assertIn("VERIFIED", out)
            self.assertTrue(cert_path.is_file())
            html = cert_path.read_text(encoding="utf-8")
            self.assertIn("Verification Certificate", html)
            self.assertIn("SHA-256", html)

    def test_cli_verify_certificate_and_governing_law(self) -> None:
        vars_json = json.dumps({
            "Q_dot": {"unit": "W", "value": 5000.0},
            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
            "A_area": {"unit": "m^2", "value": 2.0},
            "T1": {"unit": "K", "value": 350.0},
            "T2": {"unit": "K", "value": 300.0},
        })
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main([
                "verify",
                "--equation", "Q_dot = h_conv * A_area * (T1 - T2)",
                "--vars", vars_json,
                "--format", "certificate",
            ])
        out = buf.getvalue()
        self.assertEqual(rc, 0, msg=out)
        self.assertIn("Verification Certificate", out)
        self.assertIn("VERIFIED", out)

        if importlib.util.find_spec("sympy") is not None:
            ke_vars = json.dumps({"KE": "J", "m": "kg", "v": "m/s"})
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_law = cli_main([
                    "verify",
                    "--equation", "KE = m * v^2",
                    "--vars", ke_vars,
                    "--domain", "mechanics_structures",
                    "--governing-law", "kinetic_energy",
                    "--format", "json",
                ])
            out2 = buf2.getvalue()
            self.assertEqual(rc_law, 2, msg=out2)
            payload = json.loads(out2)
            self.assertEqual(payload["status"], "ERROR_DETECTED")
            self.assertEqual(payload["checks"]["governing_law"]["status"], "failed")

    def test_live_frontier_benchmark_40_schema_self_test(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "live_frontier_llm_benchmark",
            ROOT / "benchmarks" / "live_frontier_llm_benchmark.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["live_frontier_llm_benchmark"] = mod
        spec.loader.exec_module(mod)
        data = mod.run_schema_self_test(mod.build_40_live_problems())
        self.assertEqual(data["mode"], "deterministic_schema_self_test_no_live_llm")
        self.assertEqual(data["canonical_passed"], "40/40")
        self.assertEqual(data["adversarial_traps_caught"], "40/40")
        self.assertEqual(data["failures"], [])

    def test_one_command_reproducer_verify_only_and_blind_eval_self_test(self) -> None:
        # 1. Verify one-command benchmark reproducer integrity mode
        spec_r = importlib.util.spec_from_file_location("reproduce_benchmarks", ROOT / "reproduce_benchmarks.py")
        assert spec_r and spec_r.loader
        mod_r = importlib.util.module_from_spec(spec_r)
        sys.modules["reproduce_benchmarks"] = mod_r
        spec_r.loader.exec_module(mod_r)
        rep_v = mod_r.verify_committed_artifacts()
        self.assertTrue(rep_v["passed"], msg=rep_v.get("errors"))
        self.assertEqual(rep_v["published_metrics"]["unseen_240"]["orthog_complete"], "240/240")

        # 2. Verify 3-arm end-to-end blind external evaluation harness self-test + extraction fault detection
        spec_b = importlib.util.spec_from_file_location(
            "blind_external_eval_harness",
            ROOT / "benchmarks" / "blind_external_eval_harness.py",
        )
        assert spec_b and spec_b.loader
        mod_b = importlib.util.module_from_spec(spec_b)
        sys.modules["blind_external_eval_harness"] = mod_b
        spec_b.loader.exec_module(mod_b)
        bres = mod_b.run_protocol_self_test()
        self.assertEqual(bres["mode"], "deterministic_protocol_self_test_no_live_llm")
        self.assertEqual(len(bres["blind_pack_sha256"]), 64)
        self.assertLess(bres["stage0_context_extraction"]["exact_context_rate_pct"], 100.0)
        a2 = bres["arms"]["2_dict_ast_same_rules"]
        a3 = bres["arms"]["3_complete_orthog_physguard"]
        self.assertEqual(a2["errors_caught"], a3["errors_caught"])
        self.assertGreaterEqual(a3["errors_caught"], 4)
        self.assertGreaterEqual(a3["extraction_induced_failures"], 1)
        self.assertIsNotNone(a3["mean_review_time_saved_min"])


if __name__ == "__main__":
    unittest.main()
