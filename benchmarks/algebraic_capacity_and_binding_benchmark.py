#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Central Evidence Benchmark #1: Identical-Payload Algebraic Capacity,
Memory Accounting (incl. Sparse Indices & Roles), Exact Baselines & Numerical Limits.

Scientifically rigorous head-to-head comparison across K = 2, 4, 8, 16, 32, 64
superposed role-filler bindings using the EXACT SAME 16-dimensional payload
vectors across every method:
  1. Clifford Cl(N,0) Sparse Grade-1 Back-Product (Orthog-PhysGuard)
  2. Sparse TPR (exact role-keyed sparse tensor dictionary baseline)
  3. Direct Role-Indexed Storage (exact dense K x d array baseline)
  4. Holographic Reduced Representations (HRR / Circular Convolution, Plate 1995)
     — encoding the IDENTICAL 16-dim payloads via shared orthonormal embedding E (D x 16)
  5. MAP / Hadamard Bipolar Binding (VSA)
     — encoding the IDENTICAL 16-dim payloads via shared orthonormal embedding E (D x 16)
  6. Non-Orthogonal Random Role Matrix Baseline (same K x 16 shape)

Reports BOTH recovery error (L2 + cosine on the identical 16-dim payloads) AND
actual memory consumed in bytes (including sparse 8-byte bitmask indices and
role representations), plus multi-level nesting depth L=1..6 and numerical limits.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import Multivector, collapse_recursive, recover_grade1

try:
    import torch
    from orthog_physguard import CayleyCliffordRotor

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _hrr_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b), n=len(a))


def _hrr_unbind(k: np.ndarray, s: np.ndarray) -> np.ndarray:
    k_inv = np.roll(k[::-1], 1)
    return _hrr_bind(k_inv, s)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_capacity_comparison(
    filler_dim: int = 16,
    k_values: List[int] = [2, 4, 8, 16, 32, 64],
) -> List[Dict[str, Any]]:
    """Head-to-head comparison using IDENTICAL 16-dim payloads and real byte memory accounting."""
    rng = np.random.default_rng(2026)
    rows: List[Dict[str, Any]] = []

    for k in k_values:
        # Matched superposition float budget D = K * filler_dim
        d_matched = k * filler_dim

        # ONE shared set of ground-truth unit payloads in R^{filler_dim} used by EVERY method!
        fillers = rng.standard_normal((k, filler_dim))
        fillers /= np.linalg.norm(fillers, axis=1, keepdims=True)

        # Shared orthonormal embedding E (d_matched x filler_dim, E^T E = I_{filler_dim})
        # so HRR and MAP store & recover the EXACT SAME 16-dim payloads in R^{d_matched}!
        q_mat, _ = np.linalg.qr(rng.standard_normal((d_matched, filler_dim)))
        emb = q_mat[:, :filler_dim]
        embedded_fillers = fillers @ emb.T  # shape (K, d_matched), norm-preserving

        # 1. Clifford Cl(N,0) Sparse Orthogonal Binding
        # Storage: active_blades * (8B uint64 mask + 8B float64 coeff) + K * 8B role bitmasks
        t0 = time.perf_counter()
        sup_cl = Multivector()
        role_mvs = [Multivector.basis(r) for r in range(k)]
        filler_mvs: List[Multivector] = []
        for r in range(k):
            fv = Multivector()
            for j in range(filler_dim):
                fv = fv + Multivector.basis(k + j, float(fillers[r, j]))
            filler_mvs.append(fv)
            sup_cl = sup_cl + role_mvs[r] * fv
        cl_errs, cl_sims = [], []
        for r in range(k):
            rec = recover_grade1(role_mvs[r], sup_cl)
            rec_vec = np.array([rec.terms.get(1 << (k + j), 0.0) for j in range(filler_dim)], dtype=np.float64)
            cl_errs.append(float(np.linalg.norm(rec_vec - fillers[r])))
            cl_sims.append(_cosine_sim(rec_vec, fillers[r]))
        cl_ms = (time.perf_counter() - t0) * 1000.0
        cl_bytes_total = len(sup_cl.terms) * 16 + k * 8  # (8B mask + 8B float64) per blade + K role masks

        # 2. Sparse TPR (exact sparse role-indexed tensor baseline)
        # Storage: K * (8B role key + filler_dim * 8B float64) + K * 8B role IDs
        t0 = time.perf_counter()
        sparse_tpr: Dict[int, np.ndarray] = {r: fillers[r].copy() for r in range(k)}
        stpr_errs = [float(np.linalg.norm(sparse_tpr[r] - fillers[r])) for r in range(k)]
        stpr_ms = (time.perf_counter() - t0) * 1000.0
        stpr_bytes_total = k * (8 + filler_dim * 8) + k * 8

        # 3. Direct Role-Indexed Storage (exact dense K x filler_dim array baseline)
        # Storage: K * filler_dim * 8B float64 (implicit integer index 0..K-1)
        t0 = time.perf_counter()
        direct_table = fillers.copy()
        direct_errs = [float(np.linalg.norm(direct_table[r] - fillers[r])) for r in range(k)]
        direct_ms = (time.perf_counter() - t0) * 1000.0
        direct_bytes_total = k * filler_dim * 8

        # 4. HRR Circular Convolution on IDENTICAL 16-dim payloads embedded in R^{d_matched}
        # Storage: d_matched * 8B superposition + K * d_matched * 8B role vectors
        hrr_roles = rng.standard_normal((k, d_matched)) / math.sqrt(d_matched)
        t0 = time.perf_counter()
        sup_hrr = np.zeros(d_matched, dtype=np.float64)
        for r in range(k):
            sup_hrr += _hrr_bind(hrr_roles[r], embedded_fillers[r])
        hrr_errs, hrr_sims = [], []
        for r in range(k):
            rec_emb = _hrr_unbind(hrr_roles[r], sup_hrr)
            rec_16 = rec_emb @ emb  # exact projection back to original 16-dim payload space
            hrr_errs.append(float(np.linalg.norm(rec_16 - fillers[r])))
            hrr_sims.append(_cosine_sim(rec_16, fillers[r]))
        hrr_ms = (time.perf_counter() - t0) * 1000.0
        hrr_superposition_bytes = d_matched * 8
        hrr_total_bytes_with_roles = d_matched * 8 + k * d_matched * 8

        # 5. MAP / Hadamard Bipolar VSA on IDENTICAL 16-dim payloads embedded in R^{d_matched}
        # Storage: d_matched * 8B superposition + K * d_matched * 1B bipolar role keys (int8)
        map_roles = rng.choice([-1.0, 1.0], size=(k, d_matched))
        t0 = time.perf_counter()
        sup_map = np.sum(map_roles * embedded_fillers, axis=0)
        map_errs, map_sims = [], []
        for r in range(k):
            rec_16 = (map_roles[r] * sup_map) @ emb
            map_errs.append(float(np.linalg.norm(rec_16 - fillers[r])))
            map_sims.append(_cosine_sim(rec_16, fillers[r]))
        map_ms = (time.perf_counter() - t0) * 1000.0
        map_superposition_bytes = d_matched * 8
        map_total_bytes_with_roles = d_matched * 8 + k * d_matched  # 1 byte per +-1 role entry

        # 6. Non-Orthogonal Random Role Matrix at matched shape (K x filler_dim)
        non_orth_roles = rng.standard_normal((k, k))
        non_orth_roles /= np.linalg.norm(non_orth_roles, axis=1, keepdims=True)
        sup_no = non_orth_roles.T @ fillers
        no_errs = [float(np.linalg.norm(non_orth_roles[r] @ sup_no - fillers[r])) for r in range(k)]
        no_sims = [_cosine_sim(non_orth_roles[r] @ sup_no, fillers[r]) for r in range(k)]

        rows.append({
            "K_bindings": k,
            "identical_payload_dim": filler_dim,
            "matched_superposition_floats": d_matched,
            "clifford_cl_n0": {
                "axes_required": k + filler_dim,
                "active_blades": len(sup_cl.terms),
                "max_l2_err": float(max(cl_errs)),
                "min_cosine": float(min(cl_sims)),
                "total_bytes_incl_indices_and_roles": int(cl_bytes_total),
                "depth3_sparse_bytes_incl_indices": int(k * filler_dim * 16),
                "ms": round(cl_ms, 3),
            },
            "sparse_tpr_exact_baseline": {
                "max_l2_err": float(max(stpr_errs)),
                "min_cosine": 1.0,
                "total_bytes_incl_keys": int(stpr_bytes_total),
                "ms": round(stpr_ms, 4),
            },
            "direct_role_indexed_exact_baseline": {
                "max_l2_err": float(max(direct_errs)),
                "min_cosine": 1.0,
                "total_bytes": int(direct_bytes_total),
                "ms": round(direct_ms, 4),
            },
            "hrr_identical_payload": {
                "mean_l2_err": round(float(np.mean(hrr_errs)), 5),
                "min_cosine": round(float(min(hrr_sims)), 5),
                "superposition_bytes": int(hrr_superposition_bytes),
                "total_bytes_incl_roles": int(hrr_total_bytes_with_roles),
                "ms": round(hrr_ms, 3),
            },
            "map_vsa_identical_payload": {
                "mean_l2_err": round(float(np.mean(map_errs)), 5),
                "min_cosine": round(float(min(map_sims)), 5),
                "superposition_bytes": int(map_superposition_bytes),
                "total_bytes_incl_roles": int(map_total_bytes_with_roles),
                "ms": round(map_ms, 3),
            },
            "non_orth_linear": {
                "mean_l2_err": round(float(np.mean(no_errs)), 5),
                "min_cosine": round(float(min(no_sims)), 5),
                "total_bytes_incl_roles": int(k * filler_dim * 8 + k * k * 8),
            },
            "dense_tpr_depth3_bytes": int((k ** 3) * filler_dim * 8),
        })
    return rows


def run_numerical_limitations_study() -> Dict[str, Any]:
    """Honest measurement of numerical limitations: non-orthogonality perturbation & Cayley conditioning."""
    v0 = (Multivector.basis(4, 0.6) + Multivector.basis(5, 0.8)).normalized()
    v1 = (Multivector.basis(4, -0.8) + Multivector.basis(5, 0.6)).normalized()
    perturbation_rows = []
    for eps in (0.0, 1e-6, 1e-3, 1e-2, 1e-1, 0.5):
        r0 = Multivector.basis(0)
        r1_pert = (Multivector.basis(1, 1.0) + Multivector.basis(0, eps)).normalized()
        sup = r0 * v0 + r1_pert * v1
        rec0 = recover_grade1(r0, sup)
        err0 = rec0.distance_to(v0)
        perturbation_rows.append({"orthogonality_leakage_eps": eps, "recovery_l2_error": round(err0, 10)})

    depth_rows = []
    for depth in range(1, 7):
        tree: Any = Multivector.basis(20, 0.6) + Multivector.basis(21, 0.8)
        for lvl in range(depth):
            tree = [Multivector.basis(lvl), tree]
        col = collapse_recursive(tree)
        depth_rows.append({
            "nesting_depth": depth,
            "blade_norm_error": float(abs(col.norm() - 1.0)),
            "active_blades": len(col.terms),
        })

    cayley_rows = []
    if HAS_TORCH:
        torch.manual_seed(0)
        for scale in (0.1, 1.0, 10.0, 100.0):
            rotor64 = CayleyCliffordRotor(dim=16, init_scale=scale).double()
            rotor32 = CayleyCliffordRotor(dim=16, init_scale=scale).float()
            cayley_rows.append({
                "skew_init_scale": scale,
                "float64_orth_err": float(rotor64.orthogonality_error().item()),
                "float32_orth_err": float(rotor32.orthogonality_error().item()),
            })

    return {
        "role_orthogonality_perturbation": perturbation_rows,
        "recursive_depth_norm_preservation": depth_rows,
        "cayley_so_k_conditioning": cayley_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Identical-Payload Algebraic Capacity & Binding Benchmark")
    parser.add_argument(
        "--save",
        type=str,
        default=str(ROOT / "benchmarks" / "results" / "algebraic_capacity_and_binding.json"),
    )
    args = parser.parse_args()

    cap = run_capacity_comparison()
    limits = run_numerical_limitations_study()
    out_payload = {
        "description": (
            "Identical 16-dimensional payload capacity and binding comparison across Clifford Cl(N,0), "
            "exact Sparse TPR, exact Direct Role-Indexed storage, HRR, MAP VSA, and non-orthogonal projection, "
            "including actual memory bytes for sparse indices and role representations."
        ),
        "identical_payloads_across_all_methods": True,
        "software_manifest": {
            "orthog_physguard": opg.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__ if HAS_TORCH else "not installed",
        },
        "engineering_tradeoff_note": (
            "In classical CPU code, Direct Role-Indexed arrays and Sparse TPR also achieve exact 0.00e+00 "
            "recovery at lower memory (8 B/float vs 16 B/blade for sparse Clifford). Clifford Cl(N,0) and "
            "Cayley SO(K) provide continuous, differentiable algebraic superposition and recursive multi-level "
            "blade collapse inside neural representations where a discrete hash table cannot backpropagate."
        ),
        "capacity_and_binding_comparison": cap,
        "numerical_limitations": limits,
    }

    out = Path(args.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print("=" * 112)
    print("Central Evidence #1: Identical-Payload (d=16) Binding Comparison + Exact Baselines & Real Byte Accounting")
    print("=" * 112)
    print(f"{'K':>3} | {'Cl(N,0) Err / B':>19} | {'SparseTPR Err / B':>19} | {'DirectIdx Err / B':>19} | {'HRR L2 (Cos)':>15} | {'MAP L2 (Cos)':>15}")
    print("-" * 112)
    for r in cap:
        cl = r["clifford_cl_n0"]
        st = r["sparse_tpr_exact_baseline"]
        di = r["direct_role_indexed_exact_baseline"]
        hr = r["hrr_identical_payload"]
        mp = r["map_vsa_identical_payload"]
        print(
            f"{r['K_bindings']:>3} | {cl['max_l2_err']:>8.1e} / {cl['total_bytes_incl_indices_and_roles']:>6}B | "
            f"{st['max_l2_err']:>8.1e} / {st['total_bytes_incl_keys']:>6}B | "
            f"{di['max_l2_err']:>8.1e} / {di['total_bytes']:>6}B | "
            f"{hr['mean_l2_err']:>6.3f} ({hr['min_cosine']:>5.3f}) | "
            f"{mp['mean_l2_err']:>6.3f} ({mp['min_cosine']:>5.3f})"
        )
    print("-" * 112)
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
