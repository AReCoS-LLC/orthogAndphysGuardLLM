# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles unit tests for Module C2 Gain-Scheduled Kalman Memory Governor."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from orthog_physguard import (
    GainScheduledKalmanMemoryGovernor,
    GovernorConfig,
    GovernorStepInfo,
)


def test_c2_exact_zero_drift_on_isolated_spike():
    """An isolated 10-sigma unverified hallucination spike must produce EXACT 0.0 state drift."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35, k_confirm=2)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    true_x = np.array([12.0, 4.5, 2.2, 3.8], dtype=np.float64)
    for _ in range(10):
        gov.step(true_x, verified=True)
    before = gov.x.copy()
    spike = true_x + np.array([8.0, -6.0, 5.0, -7.0], dtype=np.float64)
    after, info = gov.step(spike, verified=False)
    assert isinstance(info, GovernorStepInfo)
    assert info.action == "gated_outlier"
    assert np.allclose(after, before, atol=1e-12), f"Expected 0 drift on 1-shot spike, got {np.linalg.norm(after - before)}"


def test_c2_verified_shift_tracks_in_one_step():
    """A C1-verified regime shift must lock onto the new state immediately in 1 step."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    x_old = np.array([10.0, 3.0, 1.5, 4.0])
    for _ in range(15):
        gov.step(x_old, verified=True)
    x_new = np.array([16.0, 5.0, 2.8, 3.1])
    est, info = gov.step(x_new, verified=True)
    assert info.action == "verified_shift"
    assert np.linalg.norm(est - x_new) < 0.05


def test_c2_unverified_persistent_shift_confirms_and_converges():
    """A genuine persistent unverified shift must confirm after k_confirm consistent draws (zero lock-in)."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35, k_confirm=2)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    rng = np.random.default_rng(123)
    x_old = np.array([10.0, 3.0, 1.5, 4.0])
    for _ in range(20):
        gov.step(x_old + rng.normal(0.0, 0.35, size=4), verified=False)

    x_new = np.array([15.0, 6.0, 3.5, 2.5])
    _, info1 = gov.step(x_new + np.array([0.1, -0.1, 0.05, -0.05]), verified=False)
    assert info1.action == "gated_outlier"
    est2, info2 = gov.step(x_new + np.array([-0.1, 0.1, -0.05, 0.05]), verified=False)
    assert info2.action == "confirmed_shift"
    assert np.linalg.norm(est2 - x_new) < 0.35


def test_c2_joseph_covariance_stays_strictly_spd_over_1000_steps():
    """Joseph-form covariance P_t must stay symmetric positive definite across 1,000 mixed noisy steps."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    rng = np.random.default_rng(777)
    x_true = np.zeros(4)
    for t in range(1000):
        if t % 200 == 0:
            x_true = rng.normal(0.0, 5.0, size=4)
        ver = (t % 7 == 0)
        if not ver and rng.random() < 0.15:
            y = x_true + rng.normal(0.0, 8.0, size=4)
        else:
            sig = cfg.sigma_verified if ver else cfg.sigma_unverified
            y = x_true + rng.normal(0.0, sig, size=4)
        gov.step(y, verified=ver)
        assert np.allclose(gov.P, gov.P.T, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(gov.P))) > 0.0
