#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Milestone 4 Production Load, Concurrency, Bounded-Execution & Footprint Benchmark.

Measures and records real production runtime characteristics on this workstation:
  1. Routine Stages 1-4 latency distribution (p50, p95, p99, mean, throughput)
  2. Opt-in Stage 5 symbolic governing-law latency distribution (p50, p95, mean)
     strictly separated from routine checks
  3. Bounded batch throughput (N = 100 equations/batch)
  4. Live concurrent HTTP REST API capacity (C = 1, 4, 8, 16 concurrent threads
     against ThreadingHTTPServer: req/s, p50, p95, error count)
  5. Bounded-execution resource guards (oversized equation > 4096 chars, deep
     AST nesting > 64, oversized HTTP body > 1 MiB -> HTTP 413, oversized batch)
  6. CPU RAM footprint (tracemalloc peak KB + OS working set RSS MB)
  7. Total correction cost model ($0.00 local verifier compute + LLM retry tokens)

Run:
    python benchmarks/production_load_benchmark.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import sys
import threading
import time
import tracemalloc
from typing import Any, Dict, List
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import (
    MAX_AST_DEPTH,
    MAX_BATCH_ITEMS,
    MAX_EQUATION_CHARS,
    MAX_REQUEST_BYTES,
    create_server,
    dispatch_api_request,
    get_ruleset_manifest,
    verify_batch,
    verify_engineering_answer,
    verify_governing_law,
)


def _process_rss_mb() -> float:
    """Measure current process RSS in MiB using OS API (zero external deps)."""
    if platform.system() == "Windows":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        hproc = k32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    try:
        import resource  # type: ignore[import-not-found]
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return 0.0


def _pct(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((q / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


MIXED_4DOMAIN_PAYLOADS: List[Dict[str, Any]] = [
    {
        "domain": "thermo_hvac",
        "equation": "Q_dot = h_conv * A_area * (T1 - T2)",
        "variables": {
            "Q_dot": {"unit": "W", "value": 5000.0},
            "h_conv": {"unit": "W/(m^2*K)", "value": 50.0},
            "A_area": {"unit": "m^2", "value": 2.0},
            "T1": {"unit": "K", "value": 350.0},
            "T2": {"unit": "K", "value": 300.0},
        },
    },
    {
        "domain": "mechanics_structures",
        "equation": "M_wall = F_tip * L_beam",
        "variables": {
            "M_wall": {"unit": "N*m", "value": 8000.0},
            "F_tip": {"unit": "N", "value": 4000.0},
            "L_beam": {"unit": "m", "value": 2.0},
        },
    },
    {
        "domain": "electrical_circuits",
        "equation": "P_tot = V_s * I_tot",
        "variables": {
            "P_tot": {"unit": "W", "value": 192.0},
            "V_s": {"unit": "V", "value": 24.0},
            "I_tot": {"unit": "A", "value": 8.0},
        },
    },
    {
        "domain": "fluid_systems",
        "equation": "Q_vol = A_pipe * v_pipe",
        "variables": {
            "Q_vol": {"unit": "m^3/s", "value": 0.25},
            "A_pipe": {"unit": "m^2", "value": 0.1},
            "v_pipe": {"unit": "m/s", "value": 2.5},
        },
    },
]

STAGE5_SAMPLE_CHECKS = [
    ("KE = (1/2) * m * v^2", "kinetic_energy"),
    ("KE = m * v^2", "kinetic_energy"),
    ("Q_dot = h_conv * A_area * (T1 - T2)", "newton_cooling"),
    ("Q_dot = h_conv * A_area * (T1 + T2)", "newton_cooling"),
    ("V_out = V_in * R2 / (R1 + R2)", "voltage_divider"),
    ("W_shaft = rho * g * Q_vol * H_pump / eta_pump", "pump_shaft_power"),
    ("P_cr = pi^2 * E * I / L^2", "euler_buckling"),
    ("delta = F * L^3 / (3 * E * I)", "cantilever_tip_deflection"),
]


def run_benchmark() -> Dict[str, Any]:
    manifest = get_ruleset_manifest()
    # Warm-up 1 call so cold import cost isn't conflated with steady-state production serving
    verify_engineering_answer(
        MIXED_4DOMAIN_PAYLOADS[0]["equation"],
        MIXED_4DOMAIN_PAYLOADS[0]["variables"],
        domain=MIXED_4DOMAIN_PAYLOADS[0]["domain"],
    )

    # 1a. Routine Stages 1-4 latency WITHOUT tracemalloc overhead (N = 400 checks)
    routine_ms: List[float] = []
    t_r0 = time.perf_counter()
    for i in range(400):
        p = MIXED_4DOMAIN_PAYLOADS[i % len(MIXED_4DOMAIN_PAYLOADS)]
        t0 = time.perf_counter()
        rep = verify_engineering_answer(p["equation"], p["variables"], domain=p["domain"])
        routine_ms.append((time.perf_counter() - t0) * 1000.0)
        assert rep.status == "VERIFIED"
    routine_wall_s = time.perf_counter() - t_r0
    routine_sorted = sorted(routine_ms)

    # 1b. Measure routine peak Python allocation delta separately with tracemalloc
    tracemalloc.start()
    for i in range(100):
        p = MIXED_4DOMAIN_PAYLOADS[i % len(MIXED_4DOMAIN_PAYLOADS)]
        verify_engineering_answer(p["equation"], p["variables"], domain=p["domain"])
    _, routine_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_routine_mb = _process_rss_mb()

    # 2. Batch verification throughput (N = 100 items)
    batch_items = [
        {"id": f"B-{i+1:03d}", **MIXED_4DOMAIN_PAYLOADS[i % len(MIXED_4DOMAIN_PAYLOADS)]}
        for i in range(100)
    ]
    t_b0 = time.perf_counter()
    brep = verify_batch(batch_items)
    batch_ms = (time.perf_counter() - t_b0) * 1000.0
    assert brep.counts.get("VERIFIED") == 100

    # 3. Live Concurrent HTTP REST API Capacity (C = 1, 4, 8, 16 concurrent threads)
    srv = create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    concurrency_results: List[Dict[str, Any]] = []
    try:
        url = f"http://127.0.0.1:{port}/v1/verify"
        encoded_payloads = [json.dumps(p).encode("utf-8") for p in MIXED_4DOMAIN_PAYLOADS]

        def _hit(idx: int) -> tuple[bool, float]:
            req = urllib.request.Request(
                url,
                data=encoded_payloads[idx % len(encoded_payloads)],
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    ok = resp.status == 200 and body.get("status") == "VERIFIED"
                    return ok, (time.perf_counter() - t0) * 1000.0
            except Exception:
                return False, (time.perf_counter() - t0) * 1000.0

        for conc in (1, 4, 8, 16):
            n_reqs = 48
            t_c0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as pool:
                outcomes = list(pool.map(_hit, range(n_reqs)))
            wall_s = time.perf_counter() - t_c0
            ok_cnt = sum(1 for ok, _ in outcomes if ok)
            lats = sorted(ms for _, ms in outcomes)
            concurrency_results.append({
                "concurrent_workers": conc,
                "requests": n_reqs,
                "succeeded": ok_cnt,
                "errors": n_reqs - ok_cnt,
                "throughput_req_per_s": round(n_reqs / max(wall_s, 1e-9), 1),
                "p50_ms": _pct(lats, 50),
                "p95_ms": _pct(lats, 95),
            })
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Bounded-execution safety checks (oversized equation, deep nesting, HTTP 413, batch cap)
    long_eq = "Q_dot = " + " + ".join(["h_conv * A_area * (T1 - T2)"] * 200)
    r_long = verify_engineering_answer(long_eq, MIXED_4DOMAIN_PAYLOADS[0]["variables"], domain="thermo_hvac")
    deep_eq = "Q_dot = " + ("(" * 80) + "h_conv * A_area * (T1 - T2)" + (")" * 80)
    r_deep = verify_engineering_answer(deep_eq, MIXED_4DOMAIN_PAYLOADS[0]["variables"], domain="thermo_hvac")
    code_413, _, _ = dispatch_api_request("POST", "/v1/verify", b"x" * (MAX_REQUEST_BYTES + 16))
    batch_cap_enforced = False
    try:
        verify_batch(batch_items * 6)  # 600 > MAX_BATCH_ITEMS (500)
    except ValueError:
        batch_cap_enforced = True

    bounded_guards = {
        "max_equation_chars": MAX_EQUATION_CHARS,
        "oversized_equation_status": r_long.status,
        "max_ast_depth": MAX_AST_DEPTH,
        "deep_nesting_status": r_deep.status,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "oversized_http_status_code": code_413,
        "max_batch_items": MAX_BATCH_ITEMS,
        "oversized_batch_rejected": batch_cap_enforced,
        "all_guards_passed": (
            r_long.status == "UNSUPPORTED_EXPRESSION"
            and r_deep.status == "UNSUPPORTED_EXPRESSION"
            and code_413 == 413
            and batch_cap_enforced
        ),
    }
    assert bounded_guards["all_guards_passed"]

    # 5. Opt-in Stage 5 symbolic-law latency (strictly separated from routine!)
    s5_ms: List[float] = []
    # Warm-up SymPy import once, then measure warm steady-state Stage 5 latency
    verify_governing_law("F = m * a", "newton_second_law")
    for eq, law_id in STAGE5_SAMPLE_CHECKS * 2:
        t0 = time.perf_counter()
        verify_governing_law(eq, law_id)
        s5_ms.append((time.perf_counter() - t0) * 1000.0)
    s5_sorted = sorted(s5_ms)

    rss_mb = _process_rss_mb()
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": opg.__version__,
        "ruleset_version": manifest["ruleset_version"],
        "ruleset_sha256": manifest["ruleset_sha256"],
        "environment": {
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "cpu_count": (Path("/proc/cpuinfo").exists() and 0) or (len(list(range(1))) and __import__("os").cpu_count()),
        },
        "routine_stages_1_to_4_sdk": {
            "n_checks": len(routine_ms),
            "p50_ms": _pct(routine_sorted, 50),
            "p95_ms": _pct(routine_sorted, 95),
            "p99_ms": _pct(routine_sorted, 99),
            "mean_ms": round(statistics.mean(routine_ms), 3),
            "throughput_eq_per_s": round(len(routine_ms) / max(routine_wall_s, 1e-9), 1),
            "peak_tracemalloc_kb": round(routine_peak_b / 1024.0, 2),
        },
        "stage5_symbolic_laws_opt_in": {
            "n_checks": len(s5_ms),
            "p50_ms": _pct(s5_sorted, 50),
            "p95_ms": _pct(s5_sorted, 95),
            "mean_ms": round(statistics.mean(s5_ms), 2),
            "note": "Warm SymPy exact rational algebra (reported strictly separately from routine Stages 1-4).",
        },
        "batch_100_equations": {
            "n_items": 100,
            "total_ms": round(batch_ms, 2),
            "per_item_mean_ms": round(batch_ms / 100.0, 3),
            "throughput_eq_per_s": round(100.0 / max(batch_ms / 1000.0, 1e-9), 1),
        },
        "concurrent_http_rest_api": concurrency_results,
        "bounded_execution_guards": bounded_guards,
        "cpu_ram_footprint": {
            "routine_peak_tracemalloc_kb": round(routine_peak_b / 1024.0, 2),
            "process_rss_routine_only_mb": rss_routine_mb,
            "process_rss_after_sympy_mb": rss_mb,
        },
        "total_correction_cost_model": {
            "local_verifier_compute_usd": 0.0,
            "assumptions": "Frontier LLM API at $3/1M input + $15/1M output tokens; 1 bounded retry on defective drafts (~350 in + ~120 out tokens = $0.00285/retry).",
            "est_usd_per_problem_at_30pct_defect_rate": round(0.30 * (350 * 3.0 + 120 * 15.0) / 1_000_000.0, 6),
            "est_usd_per_problem_at_70pct_defect_rate": round(0.70 * (350 * 3.0 + 120 * 15.0) / 1_000_000.0, 6),
        },
    }


def main() -> int:
    res = run_benchmark()
    out_path = ROOT / "benchmarks" / "results" / "production_load_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(res, indent=2)
    out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
