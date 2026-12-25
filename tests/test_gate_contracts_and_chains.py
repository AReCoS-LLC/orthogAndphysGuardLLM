#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Tests for the Repo/Code/Doc Physics Gate, SARIF 2.1.0, Coupled Chains, @physguard_verified, & Certificate Integrity."""

from __future__ import annotations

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

from orthog_physguard import (
    PhysicsVerificationError,
    VariableSpec,
    handle_mcp_message,
    latex_to_algebraic,
    physguard_verified,
    run_physics_gate,
    verify_certificate_file,
    verify_certificate_html,
    verify_document_text,
    verify_engineering_answer,
    verify_equation_chain,
)


class TestLaTeXAndRepoGate(unittest.TestCase):
    def test_latex_normalizer_algebraic_and_honest_calculus_refusal(self) -> None:
        alg = latex_to_algebraic(r"\dot{Q} = \frac{2 \pi k_{\text{ins}} L_{\text{run}} (T_{1} - T_{2})}{\ln(r_{\text{out}} / r_{\text{in}})}")
        self.assertIn("Q_dot", alg)
        self.assertIn("pi", alg)
        self.assertIn("ln(", alg)
        # Calculus operators MUST be preserved for honest UNSUPPORTED_EXPRESSION refusal
        calc = latex_to_algebraic(r"W = \int P \, dV")
        self.assertIn("integrate", calc)
        rep = verify_engineering_answer(calc, {"W": "J", "P": "Pa", "dV": "m^3"})
        self.assertEqual(rep.status, "UNSUPPORTED_EXPRESSION")

    def test_code_markdown_latex_gate_and_sarif_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 1. Clean Python file
            (tdir / "hx_clean.py").write_text(
                "# physguard: domain=thermo_hvac vars={Q_dot:W=5000, h_conv:W/(m^2*K)=50, A_area:m^2=2, T1:K=350, T2:K=300}\n"
                "Q_dot = h_conv * A_area * (T1 - T2)\n",
                encoding="utf-8",
            )
            # 2. Defective MATLAB file (missing area!)
            (tdir / "bad_conv.m").write_text(
                "% physguard: domain=thermo_hvac vars={Q_dot:W=5000, h_conv:W/(m^2*K)=50, T1:K=350, T2:K=300}\n"
                "Q_dot = h_conv * (T1 - T2);\n",
                encoding="utf-8",
            )
            # 3. Clean LaTeX file with \frac and \sqrt
            (tdir / "beam.tex").write_text(
                "% physguard: domain=mechanics_structures vars={sigma_b:Pa=80000000, M_root:N*m=8000, c_outer:m=0.05, I_xx:m^4=0.000005}\n"
                "\\begin{equation}\n"
                "  \\sigma_{b} = \\frac{M_{\\text{root}} \\cdot c_{\\text{outer}}}{I_{xx}}\n"
                "\\end{equation}\n",
                encoding="utf-8",
            )
            # 4. Clean Markdown file with electrical capacitance prefix cancellation (kOhm * uF == ms!)
            (tdir / "spec.md").write_text(
                "<!-- physguard: domain=electrical_circuits vars={tau_rc:ms=10, R:kOhm=10, C_cap:uF=1} -->\n"
                "`tau_rc = R * C_cap`\n",
                encoding="utf-8",
            )

            rep = run_physics_gate([tdir])
            self.assertFalse(rep.passed)
            self.assertEqual(len(rep.findings), 4)
            by_file = {Path(f.file).name: f for f in rep.findings}
            self.assertEqual(by_file["hx_clean.py"].report.status, "VERIFIED")
            self.assertFalse(by_file["hx_clean.py"].blocking)
            self.assertEqual(by_file["bad_conv.m"].report.status, "ERROR_DETECTED")
            self.assertTrue(by_file["bad_conv.m"].blocking)
            self.assertEqual(by_file["bad_conv.m"].line, 2)
            self.assertEqual(by_file["beam.tex"].report.status, "VERIFIED")
            self.assertEqual(by_file["spec.md"].report.status, "VERIFIED")

            # Verify SARIF 2.1.0 schema & exact line number
            sarif = json.loads(rep.to_sarif())
            self.assertEqual(sarif["version"], "2.1.0")
            results = sarif["runs"][0]["results"]
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["level"], "error")
            self.assertEqual(results[0]["locations"][0]["physicalLocation"]["region"]["startLine"], 2)
            self.assertTrue(results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"].endswith("bad_conv.m"))

            # Verify CLI `gate` exit code (2 on failure, 0 on clean file)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PY_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            p_fail = subprocess.run(
                [sys.executable, "-m", "orthog_physguard", "gate", str(tdir), "--format", "sarif"],
                capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(p_fail.returncode, 2)
            self.assertIn('"version": "2.1.0"', p_fail.stdout)

            p_ok = subprocess.run(
                [sys.executable, "-m", "orthog_physguard", "gate", str(tdir / "hx_clean.py")],
                capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(p_ok.returncode, 0, msg=p_ok.stdout + p_ok.stderr)


class TestContractsAndCertificates(unittest.TestCase):
    def test_physguard_verified_decorator_static_and_runtime(self) -> None:
        # 1. Valid function passes static & runtime checks
        @physguard_verified(
            equation="Q_dot = h_conv * A_area * (T1 - T2)",
            units={"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
            domain="thermo_hvac",
        )
        def heat_rate(h_conv: float, A_area: float, T1: float, T2: float) -> float:
            return h_conv * A_area * (T1 - T2)

        self.assertAlmostEqual(heat_rate(50.0, 2.0, 350.0, 300.0), 5000.0)

        # 2. Broken implementation fails at runtime (returns 2x wrong number!)
        @physguard_verified(
            equation="Q_dot = h_conv * A_area * (T1 - T2)",
            units={"Q_dot": "W", "h_conv": "W/(m^2*K)", "A_area": "m^2", "T1": "K", "T2": "K"},
            domain="thermo_hvac",
        )
        def buggy_heat_rate(h_conv: float, A_area: float, T1: float, T2: float) -> float:
            return 2.0 * h_conv * A_area * (T1 - T2)

        with self.assertRaises(PhysicsVerificationError):
            buggy_heat_rate(50.0, 2.0, 350.0, 300.0)

        # 3. Dimensionally broken contract fails immediately at decoration time!
        with self.assertRaises(PhysicsVerificationError):
            @physguard_verified(
                equation="Q_dot = h_conv * (T1 - T2)",
                units={"Q_dot": "W", "h_conv": "W/(m^2*K)", "T1": "K", "T2": "K"},
                domain="thermo_hvac",
            )
            def dim_broken(h_conv: float, T1: float, T2: float) -> float:
                return h_conv * (T1 - T2)

        # 4. Physical 2nd-law breach caught at runtime (COP > Carnot!)
        @physguard_verified(
            equation="COP_c = Q_evap / W_comp",
            units={"COP_c": "1", "Q_evap": "W", "W_comp": "W", "T_evap": "K", "T_cond": "K"},
            domain="thermo_hvac",
        )
        def cooling_cop(Q_evap: float, W_comp: float, T_evap: float, T_cond: float) -> float:
            return Q_evap / W_comp

        self.assertAlmostEqual(cooling_cop(4500.0, 1000.0, 275.0, 315.0), 4.5)
        with self.assertRaises(PhysicsVerificationError):
            cooling_cop(8500.0, 1000.0, 275.0, 315.0)  # 8.5 > Carnot 6.875!

    def test_certificate_sha256_integrity_and_tamper_detection(self) -> None:
        rep = verify_engineering_answer(
            "Q_dot = h_conv * A_area * (T1 - T2)",
            {
                "Q_dot": VariableSpec("W", 5000.0), "h_conv": VariableSpec("W/(m^2*K)", 50.0),
                "A_area": VariableSpec("m^2", 2.0), "T1": VariableSpec("K", 350.0), "T2": VariableSpec("K", 300.0),
            },
            domain="thermo_hvac",
        )
        cert_html = rep.to_certificate_html()
        ok = verify_certificate_html(cert_html)
        self.assertTrue(ok.authentic, msg=ok.errors)
        self.assertEqual(ok.status, "VERIFIED")

        # Tamper with visible status badge -> MUST be caught!
        spoofed_badge = cert_html.replace('<span class="badge">VERIFIED</span>', '<span class="badge">SPOOFED</span>')
        bad1 = verify_certificate_html(spoofed_badge)
        self.assertFalse(bad1.authentic)

        # Tamper with embedded JSON payload -> SHA-256 mismatch MUST be caught!
        tampered_payload = cert_html.replace('"VERIFIED"', '"ERROR_DETECTED"', 1)
        bad2 = verify_certificate_html(tampered_payload)
        self.assertFalse(bad2.authentic)

        # CLI verify-cert check
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cert.html"
            p.write_text(cert_html, encoding="utf-8")
            self.assertTrue(verify_certificate_file(p).authentic)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PY_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [sys.executable, "-m", "orthog_physguard", "verify-cert", str(p)],
                capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("AUTHENTIC", proc.stdout)


class TestCoupledChainsAndMCPTools(unittest.TestCase):
    def test_coupled_chain_propagation_and_upstream_blocking(self) -> None:
        # Clean 3-step chain: Step 1 computes M_root -> Step 2 computes sigma_b -> Step 3 computes SF
        clean = verify_equation_chain(
            steps=[
                {"id": "step1_moment", "equation": "M_root = F_tip * L_beam", "domain": "mechanics_structures"},
                {"id": "step2_stress", "equation": "sigma_b = M_root * c_outer / I_xx", "domain": "mechanics_structures"},
                {"id": "step3_sf", "equation": "SF = sigma_yield / sigma_b", "domain": "mechanics_structures"},
            ],
            shared_variables={
                "F_tip": {"unit": "N", "value": 4000.0},
                "L_beam": {"unit": "m", "value": 2.0},
                "M_root": {"unit": "N*m"},  # Computed & propagated from step 1!
                "c_outer": {"unit": "m", "value": 0.05},
                "I_xx": {"unit": "m^4", "value": 5e-6},
                "sigma_b": {"unit": "Pa"},  # Computed & propagated from step 2!
                "sigma_yield": {"unit": "Pa", "value": 250e6},
                "SF": {"unit": "1"},  # Computed from step 3 (= 3.125 >= 1.0)
            },
            default_domain="mechanics_structures",
        )
        self.assertTrue(clean.passed, msg=clean.to_markdown())
        self.assertAlmostEqual(clean.propagated_values_si["M_root"], 8000.0, places=3)
        self.assertAlmostEqual(clean.propagated_values_si["sigma_b"], 80e6, places=1)
        self.assertAlmostEqual(clean.propagated_values_si["SF"], 3.125, places=3)

        # Upstream unit-scale defect in Step 2 MUST block Step 3!
        broken = verify_equation_chain(
            steps=[
                {"id": "step1_lmtd", "equation": "dT_lm = (dT1 - dT2) / ln(dT1 / dT2)"},
                {"id": "step2_duty", "equation": "Q_kw = U * A_area * dT_lm"},
                {"id": "step3_cop", "equation": "COP_c = Q_kw / W_comp"},
            ],
            shared_variables={
                "dT1": {"unit": "K", "value": 40.0}, "dT2": {"unit": "K", "value": 20.0},
                "dT_lm": {"unit": "K"},
                "U": {"unit": "W/(m^2*K)", "value": 600.0}, "A_area": {"unit": "m^2", "value": 2.0},
                "Q_kw": {"unit": "kW", "value": 34.6}, "W_comp": {"unit": "kW", "value": 8.0},
                "COP_c": {"unit": "1", "value": 4.325},
            },
            default_domain="thermo_hvac",
        )
        self.assertFalse(broken.passed)
        self.assertEqual(broken.first_failed_step, "step2_duty")
        self.assertEqual(broken.steps[2].status, "BLOCKED_UPSTREAM")

    def test_mcp_tools_chain_and_document_gate_and_installer_dry_run(self) -> None:
        tlist = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert tlist is not None
        names = {t["name"] for t in tlist["result"]["tools"]}
        self.assertIn("verify_equation_chain", names)
        self.assertIn("verify_code_or_document", names)

        doc_resp = handle_mcp_message({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "verify_code_or_document",
                "arguments": {
                    "filename": "design.py",
                    "text": "# physguard: domain=thermo_hvac vars={Q_dot:W=5000, h_conv:W/(m^2*K)=50, T1:K=350, T2:K=300}\nQ_dot = h_conv * (T1 - T2)\n",
                },
            },
        })
        assert doc_resp is not None
        self.assertFalse(doc_resp["result"]["isError"])
        self.assertFalse(doc_resp["result"]["structuredContent"]["passed"])

        chain_resp = handle_mcp_message({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "verify_equation_chain",
                "arguments": {
                    "default_domain": "electrical_circuits",
                    "shared_variables": {"V": {"unit": "V", "value": 12.0}, "R": {"unit": "Ohm", "value": 4.0}, "I": {"unit": "A"}, "P": {"unit": "W"}},
                    "steps": [
                        {"id": "s1", "equation": "I = V / R"},
                        {"id": "s2", "equation": "P = I^2 * R"},
                    ],
                },
            },
        })
        assert chain_resp is not None
        sc = chain_resp["result"]["structuredContent"]
        self.assertTrue(sc["passed"])
        self.assertAlmostEqual(sc["propagated_values_si"]["P"], 36.0, places=3)

        # Verify plugin installer dry-run covers Cursor & VS Code alongside Claude/Gemini/Antigravity/Codex
        inst = subprocess.run(
            [sys.executable, str(ROOT / "plugins" / "orthog-physguard" / "install.py"), "--client", "all", "--dry-run"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(inst.returncode, 0, msg=inst.stderr)
        self.assertIn(".cursor", inst.stdout)
        self.assertIn(".vscode", inst.stdout)


if __name__ == "__main__":
    unittest.main()
