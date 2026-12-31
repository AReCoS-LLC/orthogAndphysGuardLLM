# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module C2 — Gain-Scheduled Luenberger / Subspace Kalman Slow Memory Governor.

First-principles estimation-theoretic memory filter protecting persistent agent/LLM state
x_t in R^d against 1-shot hallucinated/adversarial injections while rapidly tracking
genuine persistent regime shifts and C1-verified (Orthog-PhysGuard) updates:

  1. Exact Joseph-form Kalman covariance update (guaranteed symmetric positive definite P_t > 0).
  2. C1-aware measurement noise covariance: R_ver << R_unv with 1-step covariance inflation
     whenever a deterministically verified update contradicts stale memory.
  3. Exact chi^2_d Mahalanobis innovation gate (d_t^2 = nu_t^T S_t^{-1} nu_t > tau_chi2)
     giving exact zero state drift on isolated 1-shot hallucinations.
  4. Two-channel persistent regime-shift adaptation:
       - Coherent-cluster sequential confirmation (k_confirm mutually consistent out-of-gate
         observations trigger adaptive covariance inflation & cluster assimilation), AND
       - Vector Page-Hinkley / directional CUSUM on whitened in-gate innovations for moderate
         sustained drifts without observer lag lock-in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _chi2_threshold_wilson_hilferty(dof: int, alpha: float = 0.005) -> float:
    """Accurate closed-form Wilson-Hilferty upper quantile of chi^2_dof (zero SciPy dependency)."""
    d = max(int(dof), 1)
    # Normal z-quantiles for common alpha values (exact inverse error function via math.erfc search)
    # Use binary search on standard normal tail 0.5 * erfc(z / sqrt(2)) = alpha for exactness!
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tail = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if tail > alpha:
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    if d == 1:
        return z * z
    term = 1.0 - 2.0 / (9.0 * d) + z * math.sqrt(2.0 / (9.0 * d))
    return float(d * max(term, 0.1) ** 3)


@dataclass
class GovernorConfig:
    dim: int = 4
    sigma_verified: float = 0.05
    sigma_unverified: float = 0.35
    q_nominal: float = 1e-4
    init_var: float = 4.0
    gate_alpha: float = 0.005       # chi^2_d(1 - alpha) outlier gate
    verified_shift_alpha: float = 0.001
    k_confirm: int = 2              # mutually consistent out-of-gate observations to confirm unverified shift
    cluster_alpha: float = 0.01     # chi^2_d consistency radius between two unverified shift observations
    cand_ttl: int = 3               # max turns an unconfirmed out-of-gate candidate stays live
    cusum_drift_k: float = 0.75     # allowance on whitened innovation norm
    cusum_threshold_h: float = 4.5  # directional CUSUM alarm threshold for moderate sustained shifts
    min_var_floor: float = 1e-6


@dataclass
class GovernorStepInfo:
    action: str                     # "init", "verified_update", "verified_shift", "kalman_update", "gated_outlier", "confirmed_shift", "cusum_shift"
    mahalanobis_sq: float
    gate_threshold: float
    trace_P: float
    cusum_norm: float
    cand_count: int


class GainScheduledKalmanMemoryGovernor:
    """First-principles C1-aware Gain-Scheduled Kalman + Chi^2 + Coherent-Cluster + CUSUM Memory Governor."""

    def __init__(self, cfg: GovernorConfig) -> None:
        self.cfg = cfg
        self.d = int(cfg.dim)
        self.tau_gate = _chi2_threshold_wilson_hilferty(self.d, cfg.gate_alpha)
        self.tau_ver = _chi2_threshold_wilson_hilferty(self.d, cfg.verified_shift_alpha)
        # Distance between two independent N(mu, sigma_unv^2 I) draws has variance 2 * sigma_unv^2 I
        self.tau_cluster = 2.0 * _chi2_threshold_wilson_hilferty(self.d, cfg.cluster_alpha)

        self.x: Optional[np.ndarray] = None
        self.P: np.ndarray = np.eye(self.d, dtype=np.float64) * float(cfg.init_var)
        self.Q_nom: np.ndarray = np.eye(self.d, dtype=np.float64) * float(cfg.q_nominal)
        self.R_ver: np.ndarray = np.eye(self.d, dtype=np.float64) * (float(cfg.sigma_verified) ** 2)
        self.R_unv: np.ndarray = np.eye(self.d, dtype=np.float64) * (float(cfg.sigma_unverified) ** 2)

        # Pending out-of-gate cluster state for coherent jump-shift confirmation
        self._cand_mean: Optional[np.ndarray] = None
        self._cand_count: int = 0
        self._cand_age: int = 0

        # Directional whitened-innovation CUSUM vector for moderate in-gate shifts
        self._cusum_vec: np.ndarray = np.zeros(self.d, dtype=np.float64)

    def reset(self, x0: Optional[np.ndarray] = None) -> None:
        self.x = None if x0 is None else np.asarray(x0, dtype=np.float64).reshape(self.d).copy()
        self.P = np.eye(self.d, dtype=np.float64) * float(self.cfg.init_var)
        self._cand_mean = None
        self._cand_count = 0
        self._cand_age = 0
        self._cusum_vec = np.zeros(self.d, dtype=np.float64)

    def _joseph_update(self, P_pred: np.ndarray, R: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.x is not None
        S = P_pred + R
        K = np.linalg.solve(S.T, P_pred.T).T
        x_new = self.x + K @ (y - self.x)
        I_K = np.eye(self.d, dtype=np.float64) - K
        P_new = I_K @ P_pred @ I_K.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)
        # Ensure strict numerical SPD floor on diagonal
        diag_min = float(np.min(np.linalg.eigvalsh(P_new)))
        if diag_min < self.cfg.min_var_floor:
            P_new = P_new + (self.cfg.min_var_floor - diag_min) * np.eye(self.d, dtype=np.float64)
        return x_new, P_new

    def step(self, y: np.ndarray, *, verified: bool = False) -> Tuple[np.ndarray, GovernorStepInfo]:
        y_vec = np.asarray(y, dtype=np.float64).reshape(self.d)
        if self.x is None:
            self.x = y_vec.copy()
            self.P = (self.R_ver if verified else self.R_unv).copy()
            return self.x.copy(), GovernorStepInfo(
                action="init", mahalanobis_sq=0.0, gate_threshold=self.tau_gate,
                trace_P=float(np.trace(self.P)), cusum_norm=0.0, cand_count=0,
            )

        P_pred = self.P + self.Q_nom
        R = self.R_ver if verified else self.R_unv
        nu = y_vec - self.x
        S = P_pred + R
        d2 = float(nu @ np.linalg.solve(S, nu))

        # Path 1: Deterministically C1-Verified Update (Orthog-PhysGuard certified)
        if verified:
            self._cand_mean = None
            self._cand_count = 0
            self._cand_age = 0
            self._cusum_vec[:] = 0.0
            action = "verified_update"
            if d2 > self.tau_ver:
                # Verified contradiction => instantaneous physical regime shift!
                shift_var = float(np.dot(nu, nu)) / float(self.d)
                P_pred = P_pred + shift_var * np.eye(self.d, dtype=np.float64)
                action = "verified_shift"
            self.x, self.P = self._joseph_update(P_pred, R, y_vec)
            return self.x.copy(), GovernorStepInfo(
                action=action, mahalanobis_sq=d2, gate_threshold=self.tau_ver,
                trace_P=float(np.trace(self.P)), cusum_norm=0.0, cand_count=0,
            )

        # Path 2: Unverified LLM Observation — Check Exact Chi^2 Mahalanobis Gate
        if d2 > self.tau_gate:
            # Out-of-gate candidate: DO NOT corrupt x_t on a 1-shot spike!
            # Test mutual consistency with pending out-of-gate cluster.
            if self._cand_mean is not None:
                diff = y_vec - self._cand_mean
                dist_sq_norm = float(np.dot(diff, diff)) / (self.cfg.sigma_unverified ** 2)
                if dist_sq_norm <= self.tau_cluster:
                    self._cand_count += 1
                    self._cand_mean = self._cand_mean + (y_vec - self._cand_mean) / float(self._cand_count)
                    self._cand_age = 0
                else:
                    # Divergent spike -> replace stale candidate with fresh 1-count candidate
                    self._cand_mean = y_vec.copy()
                    self._cand_count = 1
                    self._cand_age = 0
            else:
                self._cand_mean = y_vec.copy()
                self._cand_count = 1
                self._cand_age = 0

            if self._cand_count >= self.cfg.k_confirm:
                # Confirmed persistent jump shift via k_confirm mutually consistent draws!
                assert self._cand_mean is not None
                shift_nu = self._cand_mean - self.x
                shift_var = float(np.dot(shift_nu, shift_nu)) / float(self.d)
                P_infl = P_pred + shift_var * np.eye(self.d, dtype=np.float64)
                R_eff = self.R_unv / float(self._cand_count)
                self.x, self.P = self._joseph_update(P_infl, R_eff, self._cand_mean)
                cnt = self._cand_count
                self._cand_mean = None
                self._cand_count = 0
                self._cand_age = 0
                self._cusum_vec[:] = 0.0
                return self.x.copy(), GovernorStepInfo(
                    action="confirmed_shift", mahalanobis_sq=d2, gate_threshold=self.tau_gate,
                    trace_P=float(np.trace(self.P)), cusum_norm=0.0, cand_count=cnt,
                )

            # Reject isolated spike cleanly (zero state corruption; gentle covariance preservation)
            return self.x.copy(), GovernorStepInfo(
                action="gated_outlier", mahalanobis_sq=d2, gate_threshold=self.tau_gate,
                trace_P=float(np.trace(self.P)), cusum_norm=float(np.linalg.norm(self._cusum_vec)),
                cand_count=self._cand_count,
            )

        # Path 3: In-Gate Unverified Observation
        if self._cand_mean is not None:
            self._cand_age += 1
            if self._cand_age >= self.cfg.cand_ttl:
                self._cand_mean = None
                self._cand_count = 0
                self._cand_age = 0

        # Directional whitened-innovation CUSUM for moderate persistent shifts inside the gate
        evals, evecs = np.linalg.eigh(S)
        S_inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(evals, 1e-12)))) @ evecs.T
        z = S_inv_sqrt @ nu
        cand_vec = self._cusum_vec + z
        cand_norm = float(np.linalg.norm(cand_vec))
        if cand_norm > self.cfg.cusum_drift_k:
            self._cusum_vec = cand_vec * ((cand_norm - self.cfg.cusum_drift_k) / cand_norm)
        else:
            self._cusum_vec[:] = 0.0
        cusum_norm = float(np.linalg.norm(self._cusum_vec))

        action = "kalman_update"
        if cusum_norm >= self.cfg.cusum_threshold_h:
            # Sustained directional bias detected -> inflate covariance cleanly
            shift_var = max(float(np.dot(nu, nu)) / float(self.d), self.cfg.sigma_unverified ** 2)
            P_pred = P_pred + shift_var * np.eye(self.d, dtype=np.float64)
            self._cusum_vec[:] = 0.0
            cusum_norm = 0.0
            action = "cusum_shift"

        self.x, self.P = self._joseph_update(P_pred, R, y_vec)
        return self.x.copy(), GovernorStepInfo(
            action=action, mahalanobis_sq=d2, gate_threshold=self.tau_gate,
            trace_P=float(np.trace(self.P)), cusum_norm=cusum_norm, cand_count=self._cand_count,
        )
