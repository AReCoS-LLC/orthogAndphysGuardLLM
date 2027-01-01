# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module C2 — Gain-Scheduled Kalman Slow Memory Governor.

First-principles estimation-theoretic memory filter protecting persistent agent/LLM state
x_t in R^d against isolated unverified hallucinated/adversarial injections while rapidly
tracking genuine persistent regime shifts and C1-verified (Orthog-PhysGuard) updates:

  1. Exact Joseph-form Kalman covariance update (guaranteed symmetric positive definite
     P_t > 0 whenever P_pred > 0 and R > 0 — zero eigenvalue floors or clamps).
  2. C1-aware measurement noise covariance: R_ver << R_unv with isotropic moment-matched
     covariance inflation P_pred + (||nu||^2 / d) I whenever a deterministically verified
     update contradicts stale memory.
  3. Exact chi^2_d Mahalanobis innovation gate (d_t^2 = nu_t^T S_t^{-1} nu_t > tau_chi2)
     giving exact zero state drift on isolated 1-shot hallucinations while propagating the
     random-walk prior covariance P_t = P_{t-1} + Q_nom on rejected turns.
  4. Two-channel persistent regime-shift adaptation:
       - Coherent-cluster sequential confirmation (k_confirm mutually consistent out-of-gate
         observations using exact variance factor (1 + 1/c) sigma_unv^2 I trigger covariance
         inflation and cluster mean assimilation with R_eff = R_unv / c), AND
       - Crosier (1988) multivariate CUSUM on Cholesky-whitened in-gate innovations with
         Page/GLR rank-1 directional covariance inflation P_pred + b_hat b_hat^T.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


def _normal_upper_quantile(tail_prob: float) -> float:
    """Upper standard-normal quantile z such that P(Z > z) = tail_prob via 60-step bisection on erfc."""
    if not (0.0 < tail_prob < 0.5):
        raise ValueError(f"tail_prob must lie in (0, 0.5), got {tail_prob}")
    lo, hi = 0.0, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid / math.sqrt(2.0)) > tail_prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _chi2_threshold_wilson_hilferty(dof: int, alpha: float = 0.005) -> float:
    """Upper (1 - alpha) quantile of chi^2_dof (exact for d = 1, 2; Wilson-Hilferty for d >= 3)."""
    d = int(dof)
    if d < 1:
        raise ValueError(f"dof must be >= 1, got {dof}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie in (0, 0.5), got {alpha}")
    if d == 1:
        # chi^2_1 = Z^2 => P(Z^2 > c) = 2 * P(Z > sqrt(c)) = alpha => c = z_{alpha/2}^2
        z_two_sided = _normal_upper_quantile(0.5 * alpha)
        return float(z_two_sided * z_two_sided)
    if d == 2:
        # chi^2_2 = Exp(1/2) => exact closed-form upper quantile -2 * ln(alpha)
        return float(-2.0 * math.log(alpha))
    z = _normal_upper_quantile(alpha)
    term = 1.0 - 2.0 / (9.0 * d) + z * math.sqrt(2.0 / (9.0 * d))
    return float(d * (term ** 3))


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
    cluster_alpha: float = 0.01     # chi^2_d consistency radius for out-of-gate cluster
    cand_ttl: int = 3               # max in-gate turns an unconfirmed out-of-gate candidate stays live
    cusum_drift_k: float = 1.25     # Crosier MCUSUM allowance (ARL_0 >> 10^3 for d = 4 while catching >= 2 sigma shifts)
    cusum_threshold_h: float = 6.5  # Crosier MCUSUM alarm threshold for moderate sustained in-gate shifts


@dataclass
class GovernorStepInfo:
    """Per-step diagnostic record.

    Note: ``cand_count`` is 0 on ``verified_*`` paths (pending candidates are cleared on verified
    updates), and ``cusum_norm`` is 0.0 immediately after any reset/shift assimilation.
    """

    action: str                     # "init", "verified_update", "verified_shift", "kalman_update", "gated_outlier", "confirmed_shift", "cusum_shift"
    mahalanobis_sq: float
    gate_threshold: float
    trace_P: float
    cusum_norm: float
    cand_count: int


class GainScheduledKalmanMemoryGovernor:
    """First-principles C1-aware Gain-Scheduled Kalman + Chi^2 + Coherent-Cluster + Crosier MCUSUM Governor."""

    def __init__(self, cfg: GovernorConfig) -> None:
        if cfg.sigma_verified <= 0.0 or cfg.sigma_unverified <= 0.0:
            raise ValueError("sigma_verified and sigma_unverified must be strictly positive")
        if cfg.q_nominal < 0.0 or cfg.init_var <= 0.0:
            raise ValueError("q_nominal must be >= 0 and init_var must be > 0")
        if cfg.k_confirm < 1:
            raise ValueError("k_confirm must be >= 1")
        self.cfg = cfg
        self.d = int(cfg.dim)
        self.tau_gate = _chi2_threshold_wilson_hilferty(self.d, cfg.gate_alpha)
        self.tau_ver = _chi2_threshold_wilson_hilferty(self.d, cfg.verified_shift_alpha)
        # Base chi^2_d(1 - cluster_alpha); scaled by exact variance factor (1 + 1/c) for a
        # running mean of c iid draws versus a new independent draw.
        self.tau_cluster_base = _chi2_threshold_wilson_hilferty(self.d, cfg.cluster_alpha)

        self.x: Optional[np.ndarray] = None
        self.P: np.ndarray = np.eye(self.d, dtype=np.float64) * float(cfg.init_var)
        self.Q_nom: np.ndarray = np.eye(self.d, dtype=np.float64) * float(cfg.q_nominal)
        self.R_ver: np.ndarray = np.eye(self.d, dtype=np.float64) * (float(cfg.sigma_verified) ** 2)
        self.R_unv: np.ndarray = np.eye(self.d, dtype=np.float64) * (float(cfg.sigma_unverified) ** 2)

        # Pending out-of-gate cluster state for coherent jump-shift confirmation
        self._cand_mean: Optional[np.ndarray] = None
        self._cand_count: int = 0
        self._cand_age: int = 0

        # Crosier (1988) MCUSUM vector + run-length / whitened-innovation sum for GLR bias estimate
        self._cusum_vec: np.ndarray = np.zeros(self.d, dtype=np.float64)
        self._cusum_z_sum: np.ndarray = np.zeros(self.d, dtype=np.float64)
        self._cusum_run_len: int = 0

    def _reset_cusum(self) -> None:
        self._cusum_vec[:] = 0.0
        self._cusum_z_sum[:] = 0.0
        self._cusum_run_len = 0

    def reset(self, x0: Optional[np.ndarray] = None) -> None:
        self.x = None if x0 is None else np.asarray(x0, dtype=np.float64).reshape(self.d).copy()
        self.P = np.eye(self.d, dtype=np.float64) * float(self.cfg.init_var)
        self._cand_mean = None
        self._cand_count = 0
        self._cand_age = 0
        self._reset_cusum()

    def _joseph_update(self, P_pred: np.ndarray, R: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact Joseph-form posterior update: P^+ = (I - K) P^- (I - K)^T + K R K^T > 0."""
        assert self.x is not None
        S = P_pred + R
        K = np.linalg.solve(S.T, P_pred.T).T
        x_new = self.x + K @ (y - self.x)
        I_K = np.eye(self.d, dtype=np.float64) - K
        P_new = I_K @ P_pred @ I_K.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)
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
            self._reset_cusum()
            action = "verified_update"
            if d2 > self.tau_ver:
                # Isotropic moment-matched jump variance: E[Delta Delta^T] ~ (||nu||^2 / d) I
                shift_var = float(np.dot(nu, nu)) / float(self.d)
                P_pred = P_pred + shift_var * np.eye(self.d, dtype=np.float64)
                action = "verified_shift"
            self.x, self.P = self._joseph_update(P_pred, R, y_vec)
            return self.x.copy(), GovernorStepInfo(
                action=action, mahalanobis_sq=d2, gate_threshold=self.tau_ver,
                trace_P=float(np.trace(self.P)), cusum_norm=0.0, cand_count=0,
            )

        # Path 2: Unverified LLM Observation — Exact Chi^2 Mahalanobis Gate
        if d2 > self.tau_gate:
            # Propagate exact random-walk prior covariance P_t = P_{t-1} + Q_nom even on rejection.
            # Note: CUSUM vector is intentionally untouched on out-of-gate spikes so isolated
            # outliers cannot contaminate the in-gate drift accumulator.
            if self._cand_mean is not None:
                diff = y_vec - self._cand_mean
                dist_sq_norm = float(np.dot(diff, diff)) / (self.cfg.sigma_unverified ** 2)
                # Exact variance of (y_new - y_bar_c) for c iid draws is (1 + 1/c) sigma_unv^2 I
                tau_cluster = (1.0 + 1.0 / float(self._cand_count)) * self.tau_cluster_base
                if dist_sq_norm <= tau_cluster:
                    self._cand_count += 1
                    self._cand_mean = self._cand_mean + (y_vec - self._cand_mean) / float(self._cand_count)
                    self._cand_age = 0
                else:
                    self._cand_mean = y_vec.copy()
                    self._cand_count = 1
                    self._cand_age = 0
            else:
                self._cand_mean = y_vec.copy()
                self._cand_count = 1
                self._cand_age = 0

            if self._cand_count >= self.cfg.k_confirm:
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
                self._reset_cusum()
                return self.x.copy(), GovernorStepInfo(
                    action="confirmed_shift", mahalanobis_sq=d2, gate_threshold=self.tau_gate,
                    trace_P=float(np.trace(self.P)), cusum_norm=0.0, cand_count=cnt,
                )

            # Exact Bayesian posterior under rejected measurement: x_t = x_{t-1}, P_t = P_pred
            self.P = P_pred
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

        # Exact Cholesky whitening: S = L L^T >= R >= sigma_ver^2 I > 0 (clamp-free)
        L_chol = np.linalg.cholesky(S)
        z = np.linalg.solve(L_chol, nu)

        # Crosier (1988) multivariate CUSUM recursion
        cand_vec = self._cusum_vec + z
        cand_norm = float(np.linalg.norm(cand_vec))
        if cand_norm > self.cfg.cusum_drift_k:
            self._cusum_vec = cand_vec * ((cand_norm - self.cfg.cusum_drift_k) / cand_norm)
            self._cusum_z_sum = self._cusum_z_sum + z
            self._cusum_run_len += 1
        else:
            self._reset_cusum()
        cusum_norm = float(np.linalg.norm(self._cusum_vec))

        action = "kalman_update"
        if cusum_norm >= self.cfg.cusum_threshold_h and self._cusum_run_len > 0:
            # First-principles Page/GLR rank-1 directional covariance inflation:
            # MLE whitened mean shift z_hat = (1/N) sum_{j=1}^N z_j, physical bias b_hat = L z_hat.
            z_hat = self._cusum_z_sum / float(self._cusum_run_len)
            b_hat = L_chol @ z_hat
            P_pred = P_pred + np.outer(b_hat, b_hat)
            self._reset_cusum()
            cusum_norm = 0.0
            action = "cusum_shift"

        self.x, self.P = self._joseph_update(P_pred, R, y_vec)
        return self.x.copy(), GovernorStepInfo(
            action=action, mahalanobis_sq=d2, gate_threshold=self.tau_gate,
            trace_P=float(np.trace(self.P)), cusum_norm=cusum_norm, cand_count=self._cand_count,
        )
