#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Module C2 (Run C2-1) — 20-Seed Empirical Proof/Falsification of Slow Memory Governor.

Pre-registered in docs/PREREGISTRATION_MODULE_C2_GOVERNOR.md BEFORE execution.
Benchmarks GainScheduledKalmanMemoryGovernor head-to-head against 6 non-strawman baselines:
  1. one_shot_overwrite     (naive memory)
  2. fixed_ema              (alpha = 0.25)
  3. rolling_huber_median   (strong robust statistics: W=5 IRLS Huber initialized at median)
  4. recency_rag_majority   (production memory: W=7 recency-weighted consensus/majority cluster)
  5. c1_aware_huber_median  (adversarial fair upgrade: Huber W=5 WITH C1 verified authority)
  6. c1_aware_recency_rag   (adversarial fair upgrade: Recency RAG W=7 WITH C1 verified authority)

Across 3 regimes (n=20 seeds s201..s220, T=180 turns, d=4 HVAC/engineering plant state):
  - Regime A (spike_rejection):          steady + 15% 1-shot hallucinations (5-15 sigma)
  - Regime B (unverified_regime_shifts): 4 unverified persistent shifts + 10% 1-shot spikes
  - Regime C (mixed_c1_verified):        20% C1-verified + 80% unverified + 12% spikes + 4 shifts

Hard Kill Criterion:
  c2_kalman_governor MUST beat BOTH rolling_huber_median AND recency_rag_majority on
  pareto_loss = trajectory_rmse + 0.5 * mean_spike_drift across ALL 3 regimes at p < 0.01!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from orthog_physguard.memory_governor import GainScheduledKalmanMemoryGovernor, GovernorConfig


def _t_crit_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 19: 2.093, 20: 2.086, 30: 2.042,
    }
    if df in table:
        return table[df]
    return 1.96 if df > 30 else table[min(table.keys(), key=lambda k: abs(k - df))]


def seed_summary_with_ci(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 1 else 0.0
    hw = _t_crit_95(max(n - 1, 1)) * sem if n > 1 else 0.0
    return {
        "n_seeds": n,
        "values": [round(float(v), 6) for v in arr.tolist()],
        "mean": round(mean, 6),
        "std": round(std, 6),
        "sem": round(sem, 6),
        "t_ci95_low": round(mean - hw, 6),
        "t_ci95_high": round(mean + hw, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def paired_seed_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diffs = xa - xb
    n = int(diffs.size)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    sem_d = std_d / math.sqrt(n) if n > 1 else 0.0
    t_stat = (mean_d / sem_d) if sem_d > 1e-15 else (float("inf") if mean_d > 0 else (-float("inf") if mean_d < 0 else 0.0))
    # Two-sided exact Student-t p-value via regularized incomplete beta / normal approximation for df>=19
    if not math.isfinite(t_stat):
        p_t = 0.0 if mean_d != 0.0 else 1.0
    else:
        try:
            from scipy import stats as _sp_stats  # type: ignore

            p_t = float(_sp_stats.t.sf(abs(t_stat), df=max(n - 1, 1)) * 2.0)
        except Exception:
            p_t = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return {
        "n_seeds": n,
        "mean_diff": round(mean_d, 6),
        "std_diff": round(std_d, 6),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else t_stat,
        "p_paired_t": float(f"{p_t:.4e}") if p_t > 0.0 else 0.0,
        "wins_a_gt_b": int(np.sum(diffs > 0)),
        "ties": int(np.sum(diffs == 0)),
        "losses_a_lt_b": int(np.sum(diffs < 0)),
    }


def collect_environment_disclosure(repo_root: Path, *, require_clean_git: bool = True) -> Dict[str, Any]:
    sha = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip())
    if require_clean_git and dirty:
        raise RuntimeError(f"Dirty git tree at {repo_root}; commit cleanly before confirmatory benchmark run.")
    return {"git_commit": sha, "git_dirty": dirty, "python": sys.version.split()[0]}

C2_SEEDS: Tuple[int, ...] = tuple(range(201, 221))
SIGMA_VER: float = 0.05
SIGMA_UNV: float = 0.35


# ---------------------------------------------------------------------------
# Six Non-Strawman Baselines
# ---------------------------------------------------------------------------


class _OneShotOverwrite:
    def __init__(self, dim: int) -> None:
        self.x: Optional[np.ndarray] = None

    def step(self, y: np.ndarray, *, verified: bool = False) -> np.ndarray:
        self.x = np.asarray(y, dtype=np.float64).copy()
        return self.x.copy()


class _FixedEMA:
    def __init__(self, dim: int, alpha: float = 0.25) -> None:
        self.alpha = float(alpha)
        self.x: Optional[np.ndarray] = None

    def step(self, y: np.ndarray, *, verified: bool = False) -> np.ndarray:
        yv = np.asarray(y, dtype=np.float64)
        if self.x is None:
            self.x = yv.copy()
        else:
            self.x = (1.0 - self.alpha) * self.x + self.alpha * yv
        return self.x.copy()


class _RollingHuberMedian:
    """Windowed coordinate-wise IRLS Huber M-estimator initialized at the median (optional C1-aware)."""

    def __init__(self, dim: int, window: int = 5, delta: float = 0.5, c1_aware: bool = False) -> None:
        self.window = int(window)
        self.delta = float(delta)
        self.c1_aware = bool(c1_aware)
        self.buf: Deque[Tuple[np.ndarray, float]] = deque(maxlen=self.window)

    def step(self, y: np.ndarray, *, verified: bool = False) -> np.ndarray:
        yv = np.asarray(y, dtype=np.float64).copy()
        if self.c1_aware and verified:
            # If verified observation disagrees strongly with current buffer median, flush stale pre-shift window
            if len(self.buf) > 0:
                med = np.median(np.stack([b[0] for b in self.buf], axis=0), axis=0)
                if float(np.linalg.norm(yv - med)) > 1.0:
                    self.buf.clear()
            self.buf.append((yv, 25.0))
        else:
            self.buf.append((yv, 1.0))

        pts = np.stack([b[0] for b in self.buf], axis=0)  # (N, d)
        base_w = np.array([b[1] for b in self.buf], dtype=np.float64)  # (N,)
        if len(pts) == 1:
            return pts[0].copy()
        # Coordinate-wise weighted median init (or standard median when equal weights)
        est = np.median(pts, axis=0)
        if self.c1_aware and np.any(base_w > 1.0):
            # Initialize from weighted mean of verified points if present
            v_mask = base_w > 1.0
            est = np.mean(pts[v_mask], axis=0)
        for _ in range(6):
            r = np.abs(pts - est[None, :])
            huber_w = np.where(r <= self.delta, 1.0, self.delta / np.maximum(r, 1e-12))
            w = huber_w * base_w[:, None]
            est = np.sum(w * pts, axis=0) / np.maximum(np.sum(w, axis=0), 1e-12)
        return est


class _RecencyRAGMajority:
    """Recency-weighted consensus cluster / majority vote over sliding window (optional C1-aware)."""

    def __init__(
        self,
        dim: int,
        window: int = 7,
        decay: float = 0.85,
        radius: float = 1.2,
        c1_aware: bool = False,
    ) -> None:
        self.window = int(window)
        self.decay = float(decay)
        self.radius = float(radius)
        self.c1_aware = bool(c1_aware)
        self.buf: Deque[Tuple[np.ndarray, float]] = deque(maxlen=self.window)

    def step(self, y: np.ndarray, *, verified: bool = False) -> np.ndarray:
        yv = np.asarray(y, dtype=np.float64).copy()
        if self.c1_aware and verified:
            if len(self.buf) > 0:
                last_est = self._consensus()
                if float(np.linalg.norm(yv - last_est)) > 1.0:
                    self.buf.clear()
            self.buf.append((yv, 25.0))
        else:
            self.buf.append((yv, 1.0))
        return self._consensus()

    def _consensus(self) -> np.ndarray:
        n = len(self.buf)
        pts = np.stack([b[0] for b in self.buf], axis=0)
        auth = np.array([b[1] for b in self.buf], dtype=np.float64)
        rec = np.array([self.decay ** (n - 1 - i) for i in range(n)], dtype=np.float64)
        w = auth * rec
        if n == 1:
            return pts[0].copy()
        # Find highest-weight consensus neighborhood within radius (robust majority cluster)
        best_score = -1.0
        best_idx = n - 1
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        for i in range(n):
            in_nb = dists[i] <= self.radius
            sc = float(np.sum(w[in_nb]))
            if sc > best_score:
                best_score = sc
                best_idx = i
        in_best = dists[best_idx] <= self.radius
        wb = w[in_best]
        return np.sum(pts[in_best] * wb[:, None], axis=0) / np.maximum(np.sum(wb), 1e-12)


class _MADTrimmedMedian:
    """Strong robust statistics baseline: rolling window W=7 MAD-gated trimmed median."""

    def __init__(self, dim: int, window: int = 7, z_thresh: float = 3.0) -> None:
        self.window = int(window)
        self.z_thresh = float(z_thresh)
        self.buf: Deque[np.ndarray] = deque(maxlen=self.window)

    def step(self, y: np.ndarray, *, verified: bool = False) -> np.ndarray:
        yv = np.asarray(y, dtype=np.float64).copy()
        self.buf.append(yv)
        pts = np.stack(list(self.buf), axis=0)
        if len(pts) <= 2:
            return np.median(pts, axis=0)
        med = np.median(pts, axis=0)
        mad = np.median(np.abs(pts - med[None, :]), axis=0)
        scale = np.maximum(1.4826 * mad, 0.15)
        z = np.linalg.norm((pts - med[None, :]) / scale[None, :], axis=-1)
        inliers = pts[z <= self.z_thresh * math.sqrt(pts.shape[1])]
        if len(inliers) == 0:
            return med
        return np.mean(inliers, axis=0)


# ---------------------------------------------------------------------------
# Trajectory Generator (4 Engineering / HVAC Plant Regimes)
# ---------------------------------------------------------------------------


def generate_regime_trajectory(
    regime: str,
    *,
    seed: int,
    T: int = 180,
    dim: int = 4,
) -> Dict[str, Any]:
    """Generate realistic multi-dimensional HVAC/engineering memory trajectories."""
    rng = np.random.default_rng(seed)
    x_true = np.zeros((T, dim), dtype=np.float64)
    y_obs = np.zeros((T, dim), dtype=np.float64)
    verified = np.zeros(T, dtype=bool)
    is_spike = np.zeros(T, dtype=bool)
    shift_steps: List[int] = []

    cur = np.array([12.0, 4.5, 2.2, 3.8], dtype=np.float64) + rng.normal(0.0, 0.5, size=dim)
    obs_sigma_unv = SIGMA_UNV
    small_shifts: set[int] = set()
    ramp_vec = np.zeros(dim, dtype=np.float64)
    correlated_burst_prob = 0.0
    if regime == "spike_rejection":
        spike_prob = 0.15
        ver_prob = 0.0
        shift_times: set[int] = set()
        ver_shifts: set[int] = set()
    elif regime == "unverified_regime_shifts":
        spike_prob = 0.10
        ver_prob = 0.0
        shift_times = {35, 80, 120, 155}
        ver_shifts = set()
    elif regime == "mixed_c1_verified":
        spike_prob = 0.12
        ver_prob = 0.20
        shift_times = {35, 80, 120, 155}
        ver_shifts = {35, 120}
    elif regime == "adversarial_misspecified":
        # Stress test: 1.7x misspecified unverified noise + moderate 2.2-sigma shifts (tests CUSUM) + 12% spikes!
        spike_prob = 0.12
        ver_prob = 0.10
        shift_times = {35, 120}
        small_shifts = {75, 150}
        ver_shifts = {120}
        obs_sigma_unv = SIGMA_UNV * 1.7
    elif regime == "correlated_2shot_hallucination":
        # Gate A C2-B Regime E: LLM repeats the EXACT SAME wrong hallucinated value 2 turns in a row!
        spike_prob = 0.0
        correlated_burst_prob = 0.06
        ver_prob = 0.15
        shift_times = {40, 115}
        ver_shifts = {115}
    elif regime == "severe_3x_misspecified_and_ramp_drift":
        # Gate A C2-B Regime F: 3.0x unknown noise misspecification + continuous linear ramp drift!
        spike_prob = 0.10
        ver_prob = 0.10
        shift_times = {90}
        ver_shifts = set()
        obs_sigma_unv = SIGMA_UNV * 3.0
        d_ramp = rng.normal(0.0, 1.0, size=dim)
        ramp_vec = (d_ramp / max(float(np.linalg.norm(d_ramp)), 1e-12)) * 0.045
    else:
        raise ValueError(f"Unknown regime={regime!r}")

    pending_burst_val: Optional[np.ndarray] = None
    for t in range(T):
        cur = cur + ramp_vec
        if t in shift_times:
            # Genuine persistent setpoint/design step shift (4.5..9.5 sigma magnitude)
            direction = rng.normal(0.0, 1.0, size=dim)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            mag = float(rng.uniform(4.5, 9.5)) * SIGMA_UNV * math.sqrt(dim)
            cur = cur + direction * mag
            shift_steps.append(t)
        elif t in small_shifts:
            # Moderate 2.2-sigma in-gate shift (specifically stress-tests CUSUM adaptation!)
            direction = rng.normal(0.0, 1.0, size=dim)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            mag = 2.2 * obs_sigma_unv * math.sqrt(dim)
            cur = cur + direction * mag
            shift_steps.append(t)

        x_true[t] = cur
        if t == 0:
            ver = (regime in ("mixed_c1_verified", "adversarial_misspecified", "correlated_2shot_hallucination", "severe_3x_misspecified_and_ramp_drift"))
            verified[t] = ver
            sig = SIGMA_VER if ver else obs_sigma_unv
            y_obs[t] = cur + rng.normal(0.0, sig, size=dim)
            continue

        if t in ver_shifts:
            pending_burst_val = None
            verified[t] = True
            y_obs[t] = cur + rng.normal(0.0, SIGMA_VER, size=dim)
            continue

        near_shift = any(0 <= (t - s) <= 3 for s in shift_steps)
        if pending_burst_val is not None:
            # Turn 2 of a 2-shot correlated hallucination burst (exact same wrong claim + tiny jitter)
            is_spike[t] = True
            y_obs[t] = pending_burst_val + rng.normal(0.0, 0.1 * SIGMA_UNV, size=dim)
            pending_burst_val = None
            continue

        ver = bool(rng.random() < ver_prob)
        verified[t] = ver
        if ver:
            y_obs[t] = cur + rng.normal(0.0, SIGMA_VER, size=dim)
        elif (not near_shift) and correlated_burst_prob > 0.0 and (t + 1 < T) and (rng.random() < correlated_burst_prob):
            is_spike[t] = True
            direction = rng.normal(0.0, 1.0, size=dim)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            mag = float(rng.uniform(5.0, 12.0)) * obs_sigma_unv * math.sqrt(dim)
            pending_burst_val = cur + direction * mag
            y_obs[t] = pending_burst_val.copy()
        elif (not near_shift) and (rng.random() < spike_prob):
            is_spike[t] = True
            direction = rng.normal(0.0, 1.0, size=dim)
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            mag = float(rng.uniform(5.0, 15.0)) * obs_sigma_unv * math.sqrt(dim)
            y_obs[t] = cur + direction * mag
        else:
            y_obs[t] = cur + rng.normal(0.0, obs_sigma_unv, size=dim)

    return {
        "regime": regime,
        "seed": seed,
        "x_true": x_true,
        "y_obs": y_obs,
        "verified": verified,
        "is_spike": is_spike,
        "shift_steps": shift_steps,
    }


def _evaluate_arm_on_trajectory(arm_name: str, traj: Dict[str, Any]) -> Dict[str, float]:
    T, dim = traj["x_true"].shape
    if arm_name == "one_shot_overwrite":
        filt: Any = _OneShotOverwrite(dim)
    elif arm_name == "fixed_ema":
        filt = _FixedEMA(dim, alpha=0.25)
    elif arm_name == "rolling_huber_median":
        filt = _RollingHuberMedian(dim, window=5, delta=0.5, c1_aware=False)
    elif arm_name == "recency_rag_majority":
        filt = _RecencyRAGMajority(dim, window=7, decay=0.85, radius=1.2, c1_aware=False)
    elif arm_name == "mad_trimmed_median":
        filt = _MADTrimmedMedian(dim, window=7, z_thresh=3.0)
    elif arm_name == "c1_aware_huber_median":
        filt = _RollingHuberMedian(dim, window=5, delta=0.5, c1_aware=True)
    elif arm_name == "c1_aware_recency_rag":
        filt = _RecencyRAGMajority(dim, window=7, decay=0.85, radius=1.2, c1_aware=True)
    elif arm_name == "c2_kalman_governor":
        filt = GainScheduledKalmanMemoryGovernor(
            GovernorConfig(dim=dim, sigma_verified=SIGMA_VER, sigma_unverified=SIGMA_UNV, k_confirm=2)
        )
    elif arm_name == "c2_kalman_governor_k3":
        filt = GainScheduledKalmanMemoryGovernor(
            GovernorConfig(dim=dim, sigma_verified=SIGMA_VER, sigma_unverified=SIGMA_UNV, k_confirm=3)
        )
    else:
        raise ValueError(arm_name)

    preds = np.zeros((T, dim), dtype=np.float64)
    for t in range(T):
        res = filt.step(traj["y_obs"][t], verified=bool(traj["verified"][t]))
        preds[t] = res[0] if isinstance(res, tuple) else res

    errs = np.linalg.norm(preds - traj["x_true"], axis=-1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))

    spike_idx = np.where(traj["is_spike"])[0]
    if len(spike_idx) > 0:
        drifts = []
        rejected = 0
        for t in spike_idx:
            d = float(np.linalg.norm(preds[t] - preds[t - 1])) if t > 0 else 0.0
            drifts.append(d)
            if d < 0.5 * SIGMA_UNV:
                rejected += 1
        mean_spike_drift = float(np.mean(drifts))
        max_spike_drift = float(np.max(drifts))
        spike_rej_pct = 100.0 * rejected / float(len(spike_idx))
    else:
        mean_spike_drift = 0.0
        max_spike_drift = 0.0
        spike_rej_pct = 100.0

    shift_steps = traj["shift_steps"]
    if shift_steps:
        lags = []
        for s in shift_steps:
            lag = 15
            for k in range(0, min(15, T - s)):
                if errs[s + k] < 1.5 * SIGMA_UNV * math.sqrt(dim):
                    lag = k
                    break
            lags.append(lag)
        mean_shift_lag = float(np.mean(lags))
    else:
        mean_shift_lag = 0.0

    pareto_loss = rmse + 0.5 * mean_spike_drift
    return {
        "trajectory_rmse": round(rmse, 5),
        "mean_spike_drift": round(mean_spike_drift, 5),
        "max_spike_drift": round(max_spike_drift, 5),
        "spike_rejection_pct": round(spike_rej_pct, 2),
        "mean_shift_lag_turns": round(mean_shift_lag, 3),
        "pareto_loss": round(pareto_loss, 5),
    }


def run_c2_benchmark(seeds: Sequence[int] = C2_SEEDS) -> Dict[str, Any]:
    regimes = (
        "spike_rejection",
        "unverified_regime_shifts",
        "mixed_c1_verified",
        "adversarial_misspecified",
        "correlated_2shot_hallucination",
        "severe_3x_misspecified_and_ramp_drift",
    )
    core_regimes = ("spike_rejection", "unverified_regime_shifts", "mixed_c1_verified")
    arms = (
        "one_shot_overwrite",
        "fixed_ema",
        "rolling_huber_median",
        "mad_trimmed_median",
        "recency_rag_majority",
        "c1_aware_huber_median",
        "c1_aware_recency_rag",
        "c2_kalman_governor",
        "c2_kalman_governor_k3",
    )

    out: Dict[str, Any] = {
        "benchmark": "Module C2 (Run C2-1) — 20-Seed Slow Memory Governor Benchmark",
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "regimes": {},
    }

    all_hard_gates_passed = True
    c1_fair_gates_passed = True

    for reg in regimes:
        per_arm: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
        for s in seeds:
            # Use deterministic seed independent of Python hash randomization
            reg_offset = {
                "spike_rejection": 11,
                "unverified_regime_shifts": 23,
                "mixed_c1_verified": 37,
                "adversarial_misspecified": 53,
                "correlated_2shot_hallucination": 71,
                "severe_3x_misspecified_and_ramp_drift": 89,
            }[reg]
            traj = generate_regime_trajectory(reg, seed=s * 101 + reg_offset)
            for a in arms:
                per_arm[a].append(_evaluate_arm_on_trajectory(a, traj))

        summaries = {}
        for a in arms:
            summaries[a] = {
                k: seed_summary_with_ci([r[k] for r in per_arm[a]])
                for k in (
                    "pareto_loss",
                    "trajectory_rmse",
                    "mean_spike_drift",
                    "spike_rejection_pct",
                    "mean_shift_lag_turns",
                )
            }

        c2_pl = [r["pareto_loss"] for r in per_arm["c2_kalman_governor"]]
        c2_k3_pl = [r["pareto_loss"] for r in per_arm["c2_kalman_governor_k3"]]
        all_baselines = (
            "rolling_huber_median",
            "mad_trimmed_median",
            "recency_rag_majority",
            "c1_aware_huber_median",
            "c1_aware_recency_rag",
            "fixed_ema",
            "one_shot_overwrite",
        )
        paired = {}
        for base in all_baselines:
            base_pl = [r["pareto_loss"] for r in per_arm[base]]
            # Test base - c2 > 0 (positive diff => c2 has LOWER pareto_loss, i.e., C2 WINS!)
            paired[f"c2_improvement_over_{base}"] = paired_seed_test(base_pl, c2_pl)
            paired[f"c2_k3_improvement_over_{base}"] = paired_seed_test(base_pl, c2_k3_pl)
        paired["c2_k3_improvement_over_c2_k2"] = paired_seed_test(c2_pl, c2_k3_pl)

        beat_huber = (
            paired["c2_improvement_over_rolling_huber_median"]["mean_diff"] > 0.0
            and paired["c2_improvement_over_rolling_huber_median"]["p_paired_t"] < 0.01
        )
        beat_rag = (
            paired["c2_improvement_over_recency_rag_majority"]["mean_diff"] > 0.0
            and paired["c2_improvement_over_recency_rag_majority"]["p_paired_t"] < 0.01
        )
        beat_c1_huber = (
            paired["c2_improvement_over_c1_aware_huber_median"]["mean_diff"] > 0.0
            and paired["c2_improvement_over_c1_aware_huber_median"]["p_paired_t"] < 0.01
        )
        beat_c1_rag = (
            paired["c2_improvement_over_c1_aware_recency_rag"]["mean_diff"] > 0.0
            and paired["c2_improvement_over_c1_aware_recency_rag"]["p_paired_t"] < 0.01
        )
        k3_beat_all_7_p05 = all(
            paired[f"c2_k3_improvement_over_{b}"]["mean_diff"] > 0.0
            and paired[f"c2_k3_improvement_over_{b}"]["p_paired_t"] < 0.05
            for b in all_baselines
        )
        k3_beat_all_7_p01 = all(
            paired[f"c2_k3_improvement_over_{b}"]["mean_diff"] > 0.0
            and paired[f"c2_k3_improvement_over_{b}"]["p_paired_t"] < 0.01
            for b in all_baselines
        )
        if reg in core_regimes:
            if not (beat_huber and beat_rag):
                all_hard_gates_passed = False
            if not (beat_c1_huber and beat_c1_rag):
                c1_fair_gates_passed = False

        out["regimes"][reg] = {
            "summaries": summaries,
            "paired_pareto_loss": paired,
            "gates": {
                "k2_beat_rolling_huber_p01": beat_huber,
                "k2_beat_recency_rag_p01": beat_rag,
                "k2_beat_c1_aware_huber_p01": beat_c1_huber,
                "k2_beat_c1_aware_rag_p01": beat_c1_rag,
                "k3_beat_all_7_p05": k3_beat_all_7_p05,
                "k3_beat_all_7_p01": k3_beat_all_7_p01,
            },
        }

    out["overall_verdict"] = {
        "core_regimes_k2_hard_kill_criterion_passed": all_hard_gates_passed,
        "core_regimes_k2_beat_c1_aware_p01": c1_fair_gates_passed,
        "per_regime_k2_beat_c1_aware_p01": {
            reg: bool(
                out["regimes"][reg]["gates"]["k2_beat_c1_aware_huber_p01"]
                and out["regimes"][reg]["gates"]["k2_beat_c1_aware_rag_p01"]
            )
            for reg in regimes
        },
        "per_regime_k3_beat_all_7_p05": {
            reg: bool(out["regimes"][reg]["gates"]["k3_beat_all_7_p05"]) for reg in regimes
        },
        "per_regime_k3_beat_all_7_p01": {
            reg: bool(out["regimes"][reg]["gates"]["k3_beat_all_7_p01"]) for reg in regimes
        },
        "verdict": (
            "CORE_REGIMES_PROVEN_STRONG_WITH_EXPLICIT_REGIME_E_BREAKDOWN_LAW"
            if (all_hard_gates_passed and c1_fair_gates_passed)
            else ("CORE_REGIMES_PROVEN_VS_STANDARD_BASELINES" if all_hard_gates_passed else "FALSIFIED_KILL_C2")
        ),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Module C2 (Run C2-1) 20-Seed Slow Memory Governor Benchmark")
    ap.add_argument("--out", type=Path, default=ROOT / "docs_local" / "c2_live_runs" / "module_c2_governor_20seed.json")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree for local dev only.")
    args = ap.parse_args()

    env = collect_environment_disclosure(ROOT, require_clean_git=(not args.allow_dirty))
    res = run_c2_benchmark()
    res["environment"] = env
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(f"=== {res['benchmark']} ===")
    for reg, rdata in res["regimes"].items():
        print(f"\n--- REGIME: {reg} ---")
        for a, sm in rdata["summaries"].items():
            print(
                f"  {a:24s} | pareto={sm['pareto_loss']['mean']:6.4f} | rmse={sm['trajectory_rmse']['mean']:6.4f} "
                f"| spk_drift={sm['mean_spike_drift']['mean']:6.4f} | rej={sm['spike_rejection_pct']['mean']:6.2f}% "
                f"| lag={sm['mean_shift_lag_turns']['mean']:5.2f}t"
            )
        print("  GATES:", rdata["gates"])
    print("\nOVERALL VERDICT:", res["overall_verdict"])
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
