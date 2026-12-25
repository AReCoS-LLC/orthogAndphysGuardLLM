#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for zero-dependency lazy imports, CLI demo/certificate flags, and live benchmark schema."""

from __future__ import annotations

import importlib.util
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
            proc = subprocess.run(
                [sys.executable, "-m", "orthog_physguard", "demo", "--cert-out", str(cert_path)],
                capture_output=True,
                text=True,
                env=self._env_with_pythonpath(),
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            self.assertIn("ERROR_DETECTED", proc.stdout)
            self.assertIn("VERIFIED", proc.stdout)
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
        proc = subprocess.run(
            [
                sys.executable, "-m", "orthog_physguard", "verify",
                "--equation", "Q_dot = h_conv * A_area * (T1 - T2)",
                "--vars", vars_json,
                "--format", "certificate",
            ],
            capture_output=True,
            text=True,
            env=self._env_with_pythonpath(),
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Verification Certificate", proc.stdout)
        self.assertIn("VERIFIED", proc.stdout)

        if importlib.util.find_spec("sympy") is not None:
            ke_vars = json.dumps({"KE": "J", "m": "kg", "v": "m/s"})
            proc_law = subprocess.run(
                [
                    sys.executable, "-m", "orthog_physguard", "verify",
                    "--equation", "KE = m * v^2",
                    "--vars", ke_vars,
                    "--domain", "mechanics_structures",
                    "--governing-law", "kinetic_energy",
                    "--format", "json",
                ],
                capture_output=True,
                text=True,
                env=self._env_with_pythonpath(),
                timeout=45,
            )
            self.assertEqual(proc_law.returncode, 2, msg=proc_law.stdout + "\n" + proc_law.stderr)
            payload = json.loads(proc_law.stdout)
            self.assertEqual(payload["status"], "ERROR_DETECTED")
            self.assertEqual(payload["checks"]["governing_law"]["status"], "failed")

    def test_live_frontier_benchmark_40_schema_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "live_frontier_llm_benchmark.py"), "--self-test"],
            capture_output=True,
            text=True,
            env=self._env_with_pythonpath(),
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["mode"], "deterministic_schema_self_test_no_live_llm")
        self.assertEqual(data["canonical_passed"], "40/40")
        self.assertEqual(data["adversarial_traps_caught"], "40/40")
        self.assertEqual(data["failures"], [])


if __name__ == "__main__":
    unittest.main()
